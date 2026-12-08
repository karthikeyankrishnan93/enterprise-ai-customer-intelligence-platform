"""Grounded RAG generation with validated incremental SSE streaming."""

import json
import logging
from typing import Any, AsyncIterator

from rovika.rag.generation_service import (
    FALLBACK_ANSWER,
    SYSTEM_PROMPT,
    RAGGenerationError,
    RAGGenerationService,
)

logger = logging.getLogger(__name__)

STREAM_CHUNK_SIZE = 40


class _AnswerFieldParser:
    """Extract the JSON answer string incrementally from streamed content."""

    def __init__(self) -> None:
        self.raw_text = ""
        self.position = 0
        self.state = "search_key"
        self.escape_next = False
        self.unicode_remaining = 0
        self.unicode_buffer = ""

    def feed(self, chunk: str) -> str:
        self.raw_text += chunk
        output: list[str] = []

        while self.position < len(self.raw_text):
            if self.state == "search_key":
                key_position = self.raw_text.find('"answer"', self.position)

                if key_position < 0:
                    self.position = max(
                        self.position,
                        len(self.raw_text) - 8,
                    )
                    break

                self.position = key_position + len('"answer"')
                self.state = "before_value"

            elif self.state == "before_value":
                char = self.raw_text[self.position]
                self.position += 1

                if char.isspace():
                    continue
                if char != ":":
                    raise RAGGenerationError(
                        "Invalid streamed JSON answer field."
                    )
                self.state = "before_string"

            elif self.state == "before_string":
                char = self.raw_text[self.position]
                self.position += 1

                if char.isspace():
                    continue
                if char != '"':
                    raise RAGGenerationError(
                        "The streamed answer must be a JSON string."
                    )
                self.state = "in_string"

            elif self.state == "in_string":
                char = self.raw_text[self.position]
                self.position += 1

                if self.unicode_remaining:
                    self.unicode_buffer += char
                    self.unicode_remaining -= 1

                    if self.unicode_remaining == 0:
                        try:
                            output.append(
                                json.loads(
                                    '"\\u' + self.unicode_buffer + '"'
                                )
                            )
                        except json.JSONDecodeError as exc:
                            raise RAGGenerationError(
                                "Invalid Unicode escape in streamed answer."
                            ) from exc
                        self.unicode_buffer = ""
                    continue

                if self.escape_next:
                    self.escape_next = False

                    if char == "u":
                        self.unicode_remaining = 4
                        self.unicode_buffer = ""
                    else:
                        escapes = {
                            '"': '"',
                            "\\": "\\",
                            "/": "/",
                            "b": "\b",
                            "f": "\f",
                            "n": "\n",
                            "r": "\r",
                            "t": "\t",
                        }
                        if char not in escapes:
                            raise RAGGenerationError(
                                "Invalid escape in streamed answer."
                            )
                        output.append(escapes[char])
                    continue

                if char == "\\":
                    self.escape_next = True
                elif char == '"':
                    self.state = "complete"
                    break
                else:
                    output.append(char)

            else:
                break

        return "".join(output)


class StreamingRAGGenerationService:
    """Generate grounded answers and stream provisional answer tokens."""

    def __init__(
        self,
        generation_service: RAGGenerationService | None = None,
    ) -> None:
        self.generation_service = (
            generation_service or RAGGenerationService()
        )
        self.llm_client = self.generation_service.llm_client

    def _prepare_prompt(
        self,
        query: str,
        retrieval_results: list[dict[str, Any]],
        conversation_history: list[dict[str, str]] | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
        if not isinstance(query, str) or not query.strip():
            raise RAGGenerationError(
                "Query must be a non-empty string."
            )

        documents = self.generation_service._validate_retrieval_results(
            retrieval_results
        )
        history = (
            self.generation_service._validate_conversation_history(
                conversation_history
            )
        )

        selected_documents = documents[
            : self.generation_service.max_context_chunks
        ]

        context = self.generation_service._build_context(
            selected_documents
        )
        history_context = (
            self.generation_service._build_history_context(history)
        )

        user_prompt = (
            "Answer the following question using only the supplied "
            "document context.\n\n"
            "Use conversation history only to understand references "
            "in the current question. Do not use conversation history "
            "as factual evidence. If the retrieved document context "
            "does not support the answer, return the exact fallback.\n\n"
            "CONVERSATION HISTORY "
            "(reference resolution only; not a factual source):\n"
            f"{history_context}\n\n"
            f"QUESTION:\n{query.strip()}\n\n"
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            "Return the required JSON response."
        )

        return selected_documents, history, user_prompt

    async def stream_answer(
        self,
        query: str,
        retrieval_results: list[dict[str, Any]],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield provisional answer tokens, then the validated response.

        Event types:
        - token: provisional answer text
        - validated: complete citation-validated response
        """

        selected_documents, history, user_prompt = self._prepare_prompt(
            query,
            retrieval_results,
            conversation_history,
        )

        if not selected_documents:
            response = {
                "query": query.strip(),
                "answer": FALLBACK_ANSWER,
                "citations": [],
            }
            for chunk in self.split_answer(response["answer"]):
                yield {"type": "token", "content": chunk}
            yield {"type": "validated", "response": response}
            return

        parser = _AnswerFieldParser()
        response_parts: list[str] = []

        try:
            async for token in self.llm_client.generate_stream(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                top_p=0.9,
                max_tokens=self.generation_service.max_output_tokens,
            ):
                response_parts.append(token)
                answer_delta = parser.feed(token)

                if answer_delta:
                    yield {
                        "type": "token",
                        "content": answer_delta,
                    }

            response_text = "".join(response_parts)

            if parser.state != "complete":
                raise RAGGenerationError(
                    "The streamed JSON answer was incomplete."
                )

            validated_response = (
                self.generation_service._validate_response(
                    response_text,
                    selected_documents,
                )
            )

            result = {
                "query": query.strip(),
                **validated_response,
            }

            logger.info(
                "Streaming RAG response validated. "
                "Documents: %d, history messages: %d.",
                len(selected_documents),
                len(history),
            )

            yield {
                "type": "validated",
                "response": result,
            }

        except RAGGenerationError:
            raise

        except Exception as exc:
            logger.exception("Streaming RAG generation failed.")
            raise RAGGenerationError(
                "Unable to generate a validated streaming answer."
            ) from exc

    async def generate_answer(
        self,
        query: str,
        retrieval_results: list[dict[str, Any]],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Preserve the existing buffered generation interface."""

        response_parts: list[str] = []

        async for token in self.llm_client.generate_stream(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=self._prepare_prompt(
                query,
                retrieval_results,
                conversation_history,
            )[2],
            temperature=0.0,
            top_p=0.9,
            max_tokens=self.generation_service.max_output_tokens,
        ):
            response_parts.append(token)

        selected_documents, _, _ = self._prepare_prompt(
            query,
            retrieval_results,
            conversation_history,
        )

        validated_response = self.generation_service._validate_response(
            "".join(response_parts),
            selected_documents,
        )

        return {
            "query": query.strip(),
            **validated_response,
        }

    @staticmethod
    def split_answer(
        answer: str,
        chunk_size: int = STREAM_CHUNK_SIZE,
    ) -> list[str]:
        """Split a validated answer into delivery chunks."""

        if not isinstance(answer, str):
            raise ValueError("Answer must be a string.")

        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ValueError("Chunk size must be a positive integer.")

        return [
            answer[index:index + chunk_size]
            for index in range(0, len(answer), chunk_size)
        ]
    