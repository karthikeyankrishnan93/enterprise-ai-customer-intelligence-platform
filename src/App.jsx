import { useEffect, useState } from "react";
import {
  Activity, Bot, BrainCircuit, CheckCircle2, Clock3,
  Database, FileSearch, LayoutDashboard, Send,
  ShieldCheck, Sparkles, TrendingUp, XCircle,
  RefreshCw, Settings, MessageSquare, Zap
} from "lucide-react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const navigation = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "chat", label: "Knowledge Chat", icon: MessageSquare },
  { id: "agent", label: "AI Agent", icon: Bot },
  { id: "approvals", label: "Approvals", icon: ShieldCheck },
  { id: "predictions", label: "ML Predictions", icon: BrainCircuit },
  { id: "search", label: "Knowledge Search", icon: FileSearch },
];

function App() {
  const [page, setPage] = useState("dashboard");
  const [apiKey, setApiKey] = useState(() => sessionStorage.getItem("rovika_api_key") || "");
  const [reviewerKey, setReviewerKey] = useState(() => sessionStorage.getItem("rovika_reviewer_key") || "");
  const [health, setHealth] = useState("Checking");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [conversationId, setConversationId] = useState("");
  const [messages, setMessages] = useState([]);
  const [chatQuery, setChatQuery] = useState("");

  const [agentQuery, setAgentQuery] = useState("");
  const [agentResult, setAgentResult] = useState(null);
  const [pendingAction, setPendingAction] = useState("");
  const [approvalComment, setApprovalComment] = useState("");

  const [predictionType, setPredictionType] = useState("churn");
  const [predictionInput, setPredictionInput] = useState({
    employee_count: 100,
    monthly_fee: 5000,
    seats_purchased: 100,
    seats_active: 80,
    usage_hours_30d: 120,
    industry: "Technology",
    region: "India",
    country: "India",
    plan_type: "Business",
    contract_type: "Annual",
    payment_delays_90d: 0,
    support_tickets_90d: 2,
    inactivity_days: 3,
    customer_tenure_days: 365,
  });
  const [predictionResult, setPredictionResult] = useState(null);
  const [ticketText, setTicketText] = useState("");

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);

  useEffect(() => {
    checkHealth();
  }, []);

  const headers = (review = false) => ({
    "Content-Type": "application/json",
    ...(apiKey ? { "x-api-key": apiKey } : {}),
    ...(review && reviewerKey
      ? { "x-reviewer-api-key": reviewerKey }
      : {}),
  });

  async function request(path, body, review = false) {
    const response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: headers(review),
      body: JSON.stringify(body),
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : `Request failed (${response.status})`
      );
    }

    return data;
  }

  async function checkHealth() {
    try {
      const response = await fetch(`${API_BASE}/health`);
      setHealth(response.ok ? "Online" : "Unavailable");
    } catch {
      setHealth("Offline");
    }
  }

  async function sendChat(event) {
    event.preventDefault();
    if (!chatQuery.trim()) return;

    const query = chatQuery.trim();
    setChatQuery("");
    setError("");

    const assistantIndex = messages.length + 1;

    setMessages((previous) => [
      ...previous,
      { role: "user", content: query },
      {
        role: "assistant",
        content: "",
        citations: [],
        streaming: true,
      },
    ]);

    let reader;

    try {
      const response = await fetch(`${API_BASE}/chat/stream`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          query,
          conversation_id: conversationId || null,
          limit: 5,
        }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(
          data.detail || data.message || `Chat failed (${response.status})`
        );
      }

      if (!response.body) {
        throw new Error("Streaming response unavailable.");
      }

      reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamValidated = false;

      const processEvent = (rawEvent) => {
        const eventName = rawEvent
          .match(/^event:\s*(.+)$/m)?.[1]?.trim();

        const dataLines = rawEvent
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart());

        if (!eventName || dataLines.length === 0) return;

        const data = JSON.parse(dataLines.join("\n"));

        if (eventName === "metadata" && data.conversation_id) {
          setConversationId(data.conversation_id);
        } else if (eventName === "token") {
          setMessages((previous) =>
            previous.map((message, index) =>
              index === assistantIndex
                ? {
                    ...message,
                    content: message.content + (data.content || ""),
                  }
                : message
            )
          );
        } else if (eventName === "citations") {
          setMessages((previous) =>
            previous.map((message, index) =>
              index === assistantIndex
                ? {
                    ...message,
                    citations: data.citations || [],
                  }
                : message
            )
          );
        } else if (eventName === "done") {
          if (data.validated !== true) {
            throw new Error("Answer validation was not confirmed.");
          }

          streamValidated = true;
        } else if (eventName === "error") {
          throw new Error(
            data.message || data.detail || "Streaming failed."
          );
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          processEvent(rawEvent);
        }
      }

      buffer += decoder.decode();

      if (buffer.trim()) {
        processEvent(buffer);
      }

      if (!streamValidated) {
        throw new Error(
          "Stream ended without successful answer validation."
        );
      }

      setMessages((previous) =>
        previous.map((message, index) =>
          index === assistantIndex
            ? { ...message, streaming: false }
            : message
        )
      );
    } catch (err) {
      if (reader) {
        await reader.cancel().catch(() => {});
      }

      setError(err.message || "Unable to retrieve a validated answer.");

      setMessages((previous) =>
        previous.map((message, index) =>
          index === assistantIndex
            ? {
                ...message,
                content:
                  "Answer could not be validated. Please try again.",
                citations: [],
                streaming: false,
              }
            : message
        )
      );
    }
  }

  async function runAgent(event) {
    event.preventDefault();
    if (!agentQuery.trim()) return;

    setLoading(true);
    setError("");
    setAgentResult(null);
    setPendingAction("");

    try {
      const data = await request("/agent/run", {
        query: agentQuery.trim(),
        conversation_id: conversationId || null,
      });

      setAgentResult(data);

      // Backend returns pending_action_ids as a list.
      const actionId =
        data.pending_action_ids?.[0] ||
        data.pending_action?.action_id ||
        data.action_id ||
        data.pending_action_id ||
        "";

      setPendingAction(actionId);

      if (data.conversation_id) {
        setConversationId(data.conversation_id);
      }

      if (
        data.status === "approval_required" &&
        !actionId
      ) {
        setError(
          "Agent requested approval, but no pending action ID was returned. Check the backend response."
        );
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function reviewAction(decision) {
    if (!pendingAction) {
      setError("No pending approval action ID is available.");
      return;
    }

    if (!reviewerKey.trim()) {
      setError("Enter the reviewer API key in Settings before reviewing.");
      setPage("settings");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const data = await request(
        `/agent/approve/${encodeURIComponent(pendingAction)}`,
        {
          decision,
          comment: approvalComment || null,
        },
        true
      );

      setAgentResult((previous) => ({
        ...previous,
        approval_result: data,
      }));

      setPendingAction("");
      setApprovalComment("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runPrediction(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setPredictionResult(null);

    try {
      let payload;

      if (predictionType === "ticket") {
        payload = { ticket_text: ticketText };
      } else {
        const baseFields = [
          "employee_count",
          "monthly_fee",
          "seats_purchased",
          "seats_active",
          "usage_hours_30d",
          "industry",
          "region",
          "country",
          "plan_type",
          "contract_type",
        ];

        let selectedFields = [...baseFields];

        if (predictionType === "churn") {
          selectedFields.push(
            "payment_delays_90d",
            "support_tickets_90d",
            "inactivity_days"
          );
        }

        if (predictionType === "revenue") {
          selectedFields.push("customer_tenure_days");
        }

        payload = Object.fromEntries(
          selectedFields.map((key) => [
            key,
            predictionInput[key],
          ])
        );
      }

      const data = await request(
        `/predict/${predictionType}`,
        payload
      );

      setPredictionResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function searchKnowledge(event) {
    event.preventDefault();
    if (!searchQuery.trim()) return;

    setLoading(true);
    setError("");
    setSearchResults([]);

    try {
      const data = await request("/search", {
        query: searchQuery.trim(),
        limit: 5,
      });

      setSearchResults(
        data.results || data.chunks || data.matches || []
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const pageTitle =
    navigation.find((item) => item.id === page)?.label ||
    "Settings";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={25} />
          </div>
          <div>
            <h2>ROVIKA</h2>
            <span>TECHNOLOGIES</span>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <nav>
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${page === id ? "active" : ""}`}
              onClick={() => {
                setPage(id);
                setError("");
              }}
            >
              <Icon size={18} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <span
              className={`status-dot ${
                health === "Online" ? "online" : ""
              }`}
            />
            <div>
              <strong>API Status</strong>
              <small>{health}</small>
            </div>
            <button
              title="Refresh API status"
              onClick={checkHealth}
            >
              <RefreshCw size={15} />
            </button>
          </div>

          <div className="sidebar-footer">
            Enterprise AI Platform · v1.0
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div>
            <span className="breadcrumb">
              ROVIKA PLATFORM /
            </span>
            <h1>{pageTitle}</h1>
          </div>

          <div className="topbar-right">
            <span className="environment">
              <span className="status-dot online" />
              Development
            </span>

            <button
              className="icon-button"
              title="Settings"
              onClick={() => setPage("settings")}
            >
              <Settings size={19} />
            </button>

            <div className="avatar">R</div>
          </div>
        </header>

        <section className="content-area">
          {error && (
            <div className="alert error-alert">
              <XCircle size={18} />
              <span>{error}</span>
              <button onClick={() => setError("")}>
                Dismiss
              </button>
            </div>
          )}

          {page === "dashboard" && (
            <>
              <div className="welcome-row">
                <div>
                  <h2>Enterprise Intelligence Overview</h2>
                  <p>
                    Customer intelligence and operations at a glance.
                  </p>
                </div>

                <button
                  className="secondary-button"
                  onClick={checkHealth}
                >
                  <RefreshCw size={16} />
                  Refresh status
                </button>
              </div>

              <div className="stats-grid">
                <Stat
                  icon={Activity}
                  label="API Service"
                  value={health}
                  note="Backend health"
                />
                <Stat
                  icon={Database}
                  label="Knowledge Engine"
                  value="Qdrant"
                  note="Hybrid retrieval"
                />
                <Stat
                  icon={Bot}
                  label="AI Agent"
                  value="ReAct"
                  note="Maximum 15 steps"
                />
                <Stat
                  icon={ShieldCheck}
                  label="Safety Layer"
                  value="Enabled"
                  note="HITL + Guardrails"
                />
              </div>

              <div className="dashboard-grid">
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Platform Modules</h3>
                      <p>Available capabilities</p>
                    </div>
                    <Sparkles size={20} />
                  </div>

                  <div className="module-list">
                    {[
                      [
                        "RAG Knowledge Assistant",
                        "Hybrid search, citations and streaming",
                        MessageSquare,
                        "chat",
                      ],
                      [
                        "Business Operations Agent",
                        "Tool execution and approval workflow",
                        Bot,
                        "agent",
                      ],
                      [
                        "Predictive Intelligence",
                        "Churn, revenue and segmentation",
                        TrendingUp,
                        "predictions",
                      ],
                      [
                        "Knowledge Discovery",
                        "Search enterprise documents",
                        FileSearch,
                        "search",
                      ],
                    ].map(([name, description, Icon, target]) => (
                      <button
                        className="module-row"
                        key={target}
                        onClick={() => setPage(target)}
                      >
                        <span className="module-icon">
                          <Icon size={19} />
                        </span>
                        <span className="module-copy">
                          <strong>{name}</strong>
                          <small>{description}</small>
                        </span>
                        <span className="module-arrow">→</span>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="panel quick-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Quick Actions</h3>
                      <p>Start a workflow</p>
                    </div>
                    <Zap size={20} />
                  </div>

                  <button
                    className="quick-action"
                    onClick={() => setPage("chat")}
                  >
                    <MessageSquare size={18} />
                    Ask the Knowledge Assistant
                  </button>

                  <button
                    className="quick-action"
                    onClick={() => setPage("agent")}
                  >
                    <Bot size={18} />
                    Run an AI Agent task
                  </button>

                  <button
                    className="quick-action"
                    onClick={() => setPage("approvals")}
                  >
                    <ShieldCheck size={18} />
                    Review pending approvals
                  </button>

                  <button
                    className="quick-action"
                    onClick={() => setPage("predictions")}
                  >
                    <TrendingUp size={18} />
                    Generate a prediction
                  </button>
                </div>
              </div>
            </>
          )}

          {page === "chat" && (
            <div className="chat-layout panel">
              <div className="chat-heading">
                <div className="module-icon large">
                  <BrainCircuit size={22} />
                </div>

                <div>
                  <h2>Knowledge Assistant</h2>
                  <p>
                    Grounded answers from your enterprise knowledge base
                  </p>
                </div>

                <span className="live-pill">
                  ● RAG ENABLED
                </span>
              </div>

              <div className="chat-messages">
                {messages.length === 0 && (
                  <div className="empty-state">
                    <Sparkles size={32} />
                    <h3>Ask your enterprise knowledge base</h3>
                    <p>
                      Ask about policies, procedures, customers or operations.
                    </p>
                  </div>
                )}

                {messages.map((message, index) => (
                  <div
                    className={`message ${message.role}`}
                    key={index}
                  >
                    <div className="message-avatar">
                      {message.role === "user"
                        ? "U"
                        : <BrainCircuit size={17} />}
                    </div>

                    <div className="message-body">
                      <strong>
                        {message.role === "user"
                          ? "You"
                          : "Rovika Assistant"}
                      </strong>

                      <p>
                        {message.content}
                        {message.streaming && (
                          <span className="typing-cursor">▍</span>
                        )}
                      </p>

                      {message.citations?.length > 0 && (
                        <div className="citations">
                          <strong>Sources</strong>

                          {message.citations.map((citation, i) => (
                            <div className="citation" key={i}>
                              <FileSearch size={14} />
                              {citation.source ||
                                citation.filename ||
                                "Source document"}
                              {citation.page
                                ? ` · Page ${citation.page}`
                                : ""}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>

              <form className="chat-input" onSubmit={sendChat}>
                <input
                  value={chatQuery}
                  onChange={(e) => setChatQuery(e.target.value)}
                  placeholder="Ask a question about your enterprise documents..."
                />

                <button
                  className="primary-button"
                  disabled={!chatQuery.trim()}
                >
                  <Send size={17} />
                  Send
                </button>
              </form>

              <div className="input-footnote">
                Responses are grounded in retrieved documents and include source citations.
              </div>
            </div>
          )}

          {page === "agent" && (
            <div className="two-column">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Business Operations Agent</h3>
                    <p>
                      Bounded ReAct execution · Human approval for sensitive actions
                    </p>
                  </div>
                  <Bot size={22} />
                </div>

                <form onSubmit={runAgent} className="stack-form">
                  <label>Task instruction</label>

                  <textarea
                    rows="5"
                    value={agentQuery}
                    onChange={(e) => setAgentQuery(e.target.value)}
                    placeholder="Example: Review customer sales and prepare an operational summary..."
                  />

                  <button
                    className="primary-button"
                    disabled={loading || !agentQuery.trim()}
                  >
                    {loading
                      ? <RefreshCw className="spin" size={17} />
                      : <Zap size={17} />}
                    {loading ? "Executing..." : "Run Agent"}
                  </button>
                </form>
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Execution Result</h3>
                    <p>Agent response and workflow status</p>
                  </div>
                  <Activity size={20} />
                </div>

                {agentResult ? (
                  <div className="result-content">
                    <div className="result-status">
                      {agentResult.status ||
                        (agentResult.success ? "Completed" : "Returned")}
                    </div>

                    <p>
                      {agentResult.answer ||
                        agentResult.output_text ||
                        agentResult.message ||
                        "Agent execution completed."}
                    </p>

                    <div className="result-meta">
                      <span>
                        Run ID: {agentResult.run_id || "—"}
                      </span>
                      <span>
                        Steps: {agentResult.total_steps ?? agentResult.tool_calls?.length ?? "—"}
                      </span>
                      <span>
                        Tokens: {agentResult.total_tokens ?? "—"}
                      </span>
                    </div>

                    {(agentResult.steps?.length > 0 ||
                      agentResult.tool_calls?.length > 0) && (
                      <div className="steps-list">
                        <strong>Execution steps</strong>

                        {(agentResult.steps ||
                          agentResult.tool_calls).map((step, i) => (
                          <div className="step-row" key={i}>
                            <span>{i + 1}</span>
                            <pre>
                              {JSON.stringify(step, null, 2)}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}

                    {agentResult.pending_action_ids?.length > 0 && (
                      <p className="warning-text">
                        Human approval is required for this action.
                      </p>
                    )}

                    {agentResult.approval_required && (
                      <p className="warning-text">
                        This task requires human approval.
                      </p>
                    )}

                    {pendingAction && (
                      <button
                        className="secondary-button"
                        onClick={() => setPage("approvals")}
                      >
                        <ShieldCheck size={16} />
                        Go to pending approval
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="empty-state compact">
                    <Bot size={28} />
                    <p>Agent output will appear here.</p>
                  </div>
                )}
              </div>
            </div>
          )}

          {page === "approvals" && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Human-in-the-Loop Approvals</h3>
                  <p>Review and authorize sensitive agent actions</p>
                </div>
                <ShieldCheck size={22} />
              </div>

              <div className="approval-notice">
                <Clock3 size={19} />
                <span>
                  Approval is available when an agent run returns a pending action ID. No action is executed by this screen without reviewer authorization.
                </span>
              </div>

              {pendingAction ? (
                <div className="approval-card">
                  <span className="pending-badge">
                    PENDING REVIEW
                  </span>

                  <h3>Action requires approval</h3>

                  <p>
                    Action ID: <code>{pendingAction}</code>
                  </p>

                  <textarea
                    rows="3"
                    value={approvalComment}
                    onChange={(e) => setApprovalComment(e.target.value)}
                    placeholder="Optional reviewer comment..."
                  />

                  <div className="button-row">
                    <button
                      className="approve-button"
                      disabled={loading}
                      onClick={() => reviewAction("approved")}
                    >
                      <CheckCircle2 size={17} />
                      Approve
                    </button>

                    <button
                      className="reject-button"
                      disabled={loading}
                      onClick={() => reviewAction("rejected")}
                    >
                      <XCircle size={17} />
                      Reject
                    </button>
                  </div>
                </div>
              ) : (
                <div className="empty-state compact">
                  <ShieldCheck size={30} />
                  <h3>No action selected for review</h3>
                  <p>
                    Run an agent task that requests a WRITE or SEND approval. Its pending action will appear here.
                  </p>
                  <button
                    className="secondary-button"
                    onClick={() => setPage("agent")}
                  >
                    Go to AI Agent
                  </button>
                </div>
              )}

              {agentResult?.approval_result && (
                <pre className="json-result">
                  {JSON.stringify(
                    agentResult.approval_result,
                    null,
                    2
                  )}
                </pre>
              )}
            </div>
          )}

          {page === "predictions" && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Predictive Intelligence</h3>
                  <p>
                    Run trained ML models through the prediction API
                  </p>
                </div>
                <TrendingUp size={22} />
              </div>

              <div className="form-field">
                <label>Prediction type</label>

                <select
                  value={predictionType}
                  onChange={(e) => {
                    setPredictionType(e.target.value);
                    setPredictionResult(null);
                  }}
                >
                  <option value="churn">Customer Churn</option>
                  <option value="revenue">Revenue Forecast</option>
                  <option value="segmentation">Customer Segmentation</option>
                  <option value="ticket">Ticket Classification</option>
                </select>
              </div>

              {predictionType === "ticket" ? (
                <form className="stack-form" onSubmit={runPrediction}>
                  <label>Support ticket text</label>

                  <textarea
                    rows="5"
                    value={ticketText}
                    onChange={(e) => setTicketText(e.target.value)}
                    placeholder="Enter the support ticket content..."
                  />

                  <button
                    className="primary-button"
                    disabled={loading || !ticketText.trim()}
                  >
                    {loading ? "Predicting..." : "Classify Ticket"}
                  </button>
                </form>
              ) : (
                <form onSubmit={runPrediction}>
                  <div className="prediction-fields">
                    {Object.entries(predictionInput)
                      .filter(([key]) => {
                        if (predictionType === "churn") {
                          return key !== "customer_tenure_days";
                        }

                        if (predictionType === "revenue") {
                          return ![
                            "payment_delays_90d",
                            "support_tickets_90d",
                            "inactivity_days",
                          ].includes(key);
                        }

                        return ![
                          "payment_delays_90d",
                          "support_tickets_90d",
                          "inactivity_days",
                          "customer_tenure_days",
                        ].includes(key);
                      })
                      .map(([key, value]) => (
                        <div className="form-field" key={key}>
                          <label>
                            {key.replaceAll("_", " ")}
                          </label>

                          <input
                            type={
                              typeof value === "number"
                                ? "number"
                                : "text"
                            }
                            min={
                              typeof value === "number"
                                ? "0"
                                : undefined
                            }
                            step="any"
                            value={value}
                            onChange={(e) =>
                              setPredictionInput((previous) => ({
                                ...previous,
                                [key]:
                                  typeof value === "number"
                                    ? Number(e.target.value)
                                    : e.target.value,
                              }))
                            }
                          />
                        </div>
                      ))}
                  </div>

                  <button
                    className="primary-button"
                    disabled={loading}
                  >
                    {loading ? "Predicting..." : "Run Prediction"}
                  </button>
                </form>
              )}

              {predictionResult && (
                <div className="prediction-output">
                  <h3>Prediction Result</h3>
                  <pre>
                    {JSON.stringify(predictionResult, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}

          {page === "search" && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>Knowledge Discovery</h3>
                  <p>Search indexed enterprise documents</p>
                </div>
                <Database size={22} />
              </div>

              <form
                className="search-form"
                onSubmit={searchKnowledge}
              >
                <input
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search policies, procedures, customer information..."
                />

                <button
                  className="primary-button"
                  disabled={loading || !searchQuery.trim()}
                >
                  <FileSearch size={17} />
                  Search
                </button>
              </form>

              <div className="search-results">
                {searchResults.map((item, index) => (
                  <div className="search-result" key={index}>
                    <div className="result-meta">
                      <strong>Result {index + 1}</strong>
                      <span>
                        {item.score ?? item.similarity ?? ""}
                      </span>
                    </div>

                    <p>
                      {item.text ||
                        item.content ||
                        item.page_content ||
                        JSON.stringify(item)}
                    </p>

                    <small>
                      {item.source ||
                        item.filename ||
                        item.metadata?.source ||
                        "Knowledge base"}
                    </small>
                  </div>
                ))}

                {searchResults.length === 0 && (
                  <div className="empty-state compact">
                    <FileSearch size={28} />
                    <p>Search results will appear here.</p>
                  </div>
                )}
              </div>
            </div>
          )}

          {page === "settings" && (
            <div className="panel">
              <div className="panel-heading">
                <div>
                  <h3>API Settings</h3>
                  <p>
                    Configure credentials for protected platform endpoints
                  </p>
                </div>
                <Settings size={22} />
              </div>

              <div className="stack-form">
                <div className="form-field">
                  <label>API Key</label>
                  <input
                    type="password"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="Enter API key"
                    autoComplete="off"
                  />
                  <small>
                    Used for protected API requests. Saved for this browser tab session.
                  </small>
                </div>

                <div className="form-field">
                  <label>Reviewer API Key</label>
                  <input
                    type="password"
                    value={reviewerKey}
                    onChange={(e) => setReviewerKey(e.target.value)}
                    placeholder="Enter reviewer API key"
                    autoComplete="off"
                  />
                  <small>
                    Required for approving or rejecting pending agent actions.
                  </small>
                </div>

                <button
                  className="primary-button"
                  onClick={() => {
                    sessionStorage.setItem("rovika_api_key", apiKey);
                    sessionStorage.setItem("rovika_reviewer_key", reviewerKey);
                    setError("");
                  }}
                >
                  Save Credentials
                </button>

                <button
                  className="secondary-button"
                  onClick={() => {
                    sessionStorage.removeItem("rovika_api_key");
                    sessionStorage.removeItem("rovika_reviewer_key");
                    setApiKey("");
                    setReviewerKey("");
                    setError("");
                  }}
                >
                  Clear credentials
                </button>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function Stat({ icon: Icon, label, value, note }) {
  return (
    <div className="stat-card">
      <div className="stat-icon">
        <Icon size={20} />
      </div>
      <div className="stat-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{note}</small>
      </div>
    </div>
  );
}

export default App;