import React, { useState, useEffect, useMemo, useRef } from 'react';

const API_ROOT = (import.meta.env.VITE_API_URL || 'http://localhost:5000').replace(/\/$/, '');
const API_BASE_URL = `${API_ROOT}/api`;

const PRESETS = [
  {
    type: 'Explicit',
    label: 'Who burnt Madurai?',
    query: 'Who burnt Madurai in Silappatikaram?'
  },
  {
    type: 'Implicit',
    label: 'Starving People Relief',
    query: 'Who helped the hungry by distributing food during a severe famine?'
  },
  {
    type: 'Cross-Context',
    label: 'Madhavi Nun Transition',
    query: 'Trace the transition of Madhavi from a dancer in Silappatikaram to a Buddhist nun in Manimegalai.'
  }
];

const TAMIL_LETTERS = [
  'அ', 'ஆ', 'இ', 'ஈ', 'உ', 'ஊ', 'எ', 'ஏ', 'ஐ', 'ஒ', 'ஓ', 'ஔ', 'ஃ',
  'க', 'ங', 'ச', 'ஞ', 'ட', 'ண', 'த', 'ந', 'ப', 'ம', 'ய', 'ர', 'ல', 'வ', 'ழ', 'ள', 'ற', 'ன',
  'கி', 'மு', 'தே', 'மி', 'பு', 'வை', 'கை', 'கோ', 'சௌ'
];

const TAMIL_LETTER_COLORS = [
  '#e53e3e', '#dd6b20', '#d69e2e', '#38a169', '#3182ce',
  '#805ad5', '#d53f8c', '#00b5d8', '#6b46c1',
];

function renderInlineBold(text) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    return part;
  });
}

function FormattedAnswer({ text }) {
  if (!text) return null;
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="scholarly-text">
      {blocks.map((block, idx) => {
        const lines = block.split('\n').map((l) => l.trim()).filter(Boolean);
        const isList = lines.length > 0 && lines.every((l) => /^([-*•]|\d+\.)\s+/.test(l));
        if (isList) {
          return (
            <ul key={idx} className="scholarly-list">
              {lines.map((line, li) => (
                <li key={li}>{renderInlineBold(line.replace(/^([-*•]|\d+\.)\s+/, ''))}</li>
              ))}
            </ul>
          );
        }
        return (
          <p key={idx} className="scholarly-para">
            {lines.map((line, li) => (
              <React.Fragment key={li}>
                {renderInlineBold(line.replace(/^#+\s+/, ''))}
                {li < lines.length - 1 && <br />}
              </React.Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}

// Sub-component for floating Tamil background letters
function TamilBackground() {
  const letters = useMemo(() => {
    const list = [];
    for (let i = 0; i < 36; i++) {
      const char = TAMIL_LETTERS[Math.floor(Math.random() * TAMIL_LETTERS.length)];
      const color = TAMIL_LETTER_COLORS[Math.floor(Math.random() * TAMIL_LETTER_COLORS.length)];
      const size = Math.floor(Math.random() * 26) + 14;
      const left = Math.random() * 94;
      const top = Math.random() * 94;
      const delay = Math.random() * 12;
      const duration = Math.random() * 18 + 16;
      const driftX = (Math.random() - 0.5) * 60;
      const driftY = (Math.random() - 0.5) * 60;
      list.push({ id: i, char, color, size, left, top, delay, duration, driftX, driftY });
    }
    return list;
  }, []);

  return (
    <div className="tamil-bg-container" aria-hidden="true">
      {letters.map((item) => (
        <span
          key={item.id}
          className="tamil-float-char"
          style={{
            left: `${item.left}%`,
            top: `${item.top}%`,
            fontSize: `${item.size}px`,
            color: item.color,
            animationDelay: `${item.delay}s`,
            animationDuration: `${item.duration}s`,
            '--drift-x': `${item.driftX}px`,
            '--drift-y': `${item.driftY}px`,
          }}
        >
          {item.char}
        </span>
      ))}
    </div>
  );
}

export default function App() {
  const [query, setQuery] = useState('');
  const [k, setK] = useState(15);
  const [loading, setLoading] = useState(false);
  const [backendStats, setBackendStats] = useState(null);
  const [backendStatus, setBackendStatus] = useState('checking');
  const [result, setResult] = useState(null);
  const [lastSearchedQuery, setLastSearchedQuery] = useState('');
  const [error, setError] = useState(null);

  const resultsRef = useRef(null);
  const responseRef = useRef(null);
  const evidenceRef = useRef(null);
  const pipelineRef = useRef(null);

  useEffect(() => {
    fetchBackendStats();
  }, []);

  const fetchBackendStats = async () => {
    try {
      setBackendStatus('checking');
      const response = await fetch(`${API_ROOT}/health`);
      if (response.ok) {
        setBackendStatus('online');
        const statsResponse = await fetch(`${API_BASE_URL}/stats`);
        if (statsResponse.ok) {
          const stats = await statsResponse.json();
          setBackendStats(stats);
        }
      } else {
        setBackendStatus('offline');
      }
    } catch (e) {
      console.error(e);
      setBackendStatus('offline');
    }
  };

  const handleSearch = async (searchQuery) => {
    const q = (searchQuery ?? query).trim();
    if (!q) return;

    setLoading(true);
    setError(null);
    setResult(null);
    setLastSearchedQuery(q);

    if (window.innerWidth < 1024 && resultsRef.current) {
      resultsRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    try {
      const response = await fetch(`${API_BASE_URL}/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query: q, k: parseInt(k, 10) })
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.error || `Server returned status: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (e) {
      console.error(e);
      setError(e.message || 'Failed to communicate with RAG backend.');
    } finally {
      setLoading(false);
    }
  };

  const triggerPreset = (q) => {
    setQuery(q);
    handleSearch(q);
  };

  const scrollToSection = (ref) => {
    ref.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const totalChunks = backendStats?.total_chunks ?? 0;
  const silCount =
    backendStats?.epic_breakdown?.Silappatikaram ??
    backendStats?.epic_breakdown?.silappatikaram ??
    0;
  const maniCount =
    backendStats?.epic_breakdown?.Manimegalai ??
    backendStats?.epic_breakdown?.manimegalai ??
    0;

  return (
    <div className="app-container">
      <TamilBackground />

      <header className="main-header">
        <div className="header-crest">
          <span className="crest-tamil text-accent-sil">சி</span>
          <span className="crest-tamil text-accent-man">ம</span>
        </div>
        <h1 className="header-title">Twin Epics Scholar RAG</h1>
        <p className="header-subtitle">
          Source-Aware Retrieval-Augmented Generation for Classical Tamil Literature
        </p>
        <div className="header-divider">
          <span className="divider-diamond"></span>
        </div>
        <p className="header-paper-ref">NCVPRIPG 2026 • PAPER ID 277</p>
      </header>

      <main className="main-content">
        {/* Left Panel: Query Interface */}
        <section className="search-section card">
          <div className="card-decor-header">
            <span className="card-decor-tamil">அறிவகம்</span>
          </div>
          <h2 className="section-title">Query Console</h2>

          {/* Backend Status indicator */}
          <div className="status-container">
            <span className={`status-dot ${backendStatus}`}></span>
            <span className="status-text">
              Backend Server:{' '}
              {backendStatus === 'online' ? (
                <strong className="text-success">
                  Online {backendStats?.gemini_api_configured ? '(Gemini Active)' : '(Extractive Mode)'}
                </strong>
              ) : backendStatus === 'checking' ? (
                'Syncing...'
              ) : (
                <strong className="text-danger">Offline</strong>
              )}
            </span>
            {backendStatus === 'offline' && (
              <button className="btn-refresh" onClick={fetchBackendStats} type="button">
                🔄 Retry
              </button>
            )}
          </div>

          <div className="form-group">
            <label htmlFor="query-input" className="form-label">
              Enter your scholarly query in English or Tamil:
            </label>
            <textarea
              id="query-input"
              className="text-input"
              rows="3"
              placeholder="e.g., How does Kovalan's death impact Manimegalai's renunciation?"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSearch();
                }
              }}
            />
          </div>

          <div className="controls-row">
            <div className="form-group k-selector">
              <label htmlFor="k-value" className="form-label">
                Initial Chunks (k):
              </label>
              <select
                id="k-value"
                value={k}
                onChange={(e) => setK(Number(e.target.value))}
                className="select-input"
              >
                <option value={5}>5 Chunks</option>
                <option value={10}>10 Chunks</option>
                <option value={15}>15 Chunks</option>
                <option value={20}>20 Chunks</option>
              </select>
            </div>

            <button
              className="btn-primary"
              type="button"
              disabled={loading || !query.trim()}
              onClick={() => handleSearch()}
            >
              {loading ? (
                <span className="loader-inline">Searching...</span>
              ) : (
                <>
                  <span>Retrieve RAG</span>
                  <span className="btn-icon">⚡</span>
                </>
              )}
            </button>
          </div>

          {/* Quick presets */}
          <div className="presets-container">
            <span className="presets-title">Query Presets from Paper:</span>
            <div className="presets-list">
              {PRESETS.map((preset, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="preset-btn"
                  onClick={() => triggerPreset(preset.query)}
                  disabled={loading}
                >
                  <span className={`preset-badge ${preset.type.toLowerCase()}`}>
                    {preset.type}
                  </span>
                  <span className="preset-label">{preset.label}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Stats quick card */}
          {backendStats && (
            <div className="stats-card">
              <h3 className="stats-title">Corpus Stats (தேடுபொறி தரவு)</h3>
              <div className="stats-grid">
                <div className="stat-item">
                  <span className="stat-val">{totalChunks.toLocaleString()}</span>
                  <span className="stat-lbl">Total Chunks</span>
                </div>
                <div className="stat-item">
                  <span className="stat-val">{silCount.toLocaleString()}</span>
                  <span className="stat-lbl">Silappatikaram</span>
                </div>
                <div className="stat-item">
                  <span className="stat-val">{maniCount.toLocaleString()}</span>
                  <span className="stat-lbl">Manimegalai</span>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Right Panel: Results & Diagnostics */}
        <section className="results-section card" ref={resultsRef}>
          <div className="card-decor-header">
            <span className="card-decor-tamil">விளக்கம்</span>
          </div>

          {loading && (
            <div className="loading-overlay">
              <div className="spinner"></div>
              <p className="loading-msg">Searching Twin Epics Database...</p>
              <span className="loading-sub">Intent Routing → Hybrid Search → Reranking → Gemini QA</span>
            </div>
          )}

          {error && <div className="error-banner">❌ {error}</div>}

          {!result && !error && !loading && (
            <div className="empty-state">
              <div className="empty-icon">📜</div>
              <h3>Scholarly Knowledge Engine</h3>
              <p>
                Submit a query to evaluate across {totalChunks ? totalChunks.toLocaleString() : '8,296'} classical Tamil chunks. The system detects source-attribution intent and retrieves grounded verses with zero cross-context leakage.
              </p>
            </div>
          )}

          {result && !loading && (
            <div className="result-container">
              {/* Quick-jump navigation bar (helpful on mobile & long answers) */}
              <nav className="tabs-nav" aria-label="Result sections">
                <button
                  type="button"
                  className="tab-btn active"
                  onClick={() => scrollToSection(responseRef)}
                >
                  📜 Response
                </button>
                <button
                  type="button"
                  className="tab-btn"
                  onClick={() => scrollToSection(evidenceRef)}
                >
                  📖 Evidence ({result.retrieved_passages?.length || 0})
                </button>
                <button
                  type="button"
                  className="tab-btn"
                  onClick={() => scrollToSection(pipelineRef)}
                >
                  📊 Pipeline
                </button>
              </nav>

              {/* 1. Scholarly Response Section */}
              <div className="result-section-block" ref={responseRef}>
                <h3 className="section-title">📜 Scholarly Response</h3>
                <div className="academic-scroll">
                  <div className="scroll-watermark" aria-hidden="true">தமிழ் காப்பியம்</div>
                  <div className="scroll-header">
                    <span>FOLIO ID: 277</span>
                    <span>SOURCE-AWARE ATTRIBUTION SYSTEM</span>
                  </div>

                  <div className="query-display">
                    <strong>Scholarly Focus:</strong> &ldquo;{lastSearchedQuery || query}&rdquo;
                  </div>

                  <FormattedAnswer text={result.answer} />

                  <div className="scholarly-sources">
                    <span className="sources-label">Validated Context Chapters:</span>
                    <div className="sources-chips">
                      {result.sources?.map((src, i) => (
                        <span key={i} className="source-chip">🏛️ {src}</span>
                      ))}
                    </div>
                  </div>

                  <div className="scroll-footer">
                    Grounded Response Generated via Hybrid RRF + Multi-Signal Reranking
                  </div>
                </div>
              </div>

              {/* 2. Evidence (Retrieved Chunks) Section */}
              <div className="result-section-block" ref={evidenceRef}>
                <h3 className="section-title">📖 Evidence (Retrieved Chunks)</h3>
                <div className="passages-list">
                  <p className="tab-intro">
                    Showing the top context segments retrieved from {totalChunks ? totalChunks.toLocaleString() : '8,296'} Twin Epics chunks.
                  </p>
                  {result.retrieved_passages?.map((passage, idx) => (
                    <div key={idx} className="passage-card">
                      <div className="passage-header">
                        <span className={`epic-badge ${passage.epic.toLowerCase()}`}>
                          {passage.epic}
                        </span>
                        <span className="chapter-label">📖 {passage.chapter}</span>
                        <span className="score-badge">Rerank Score: {passage.score}</span>
                      </div>
                      <p className="passage-body">&ldquo;{passage.text}&rdquo;</p>
                    </div>
                  ))}
                </div>
              </div>

              {/* 3. Pipeline Performance Section */}
              <div className="result-section-block" ref={pipelineRef}>
                <h3 className="section-title">📊 Performance Profile</h3>
                <div className="pipeline-diag">
                  <h4 className="diag-section-title">Intent Classification &amp; Source Guardrails</h4>
                  <div className="diag-card text-center">
                    <span className="diag-label">Identified Target Epic:</span>
                    <div className={`intent-box ${result.intent.toLowerCase()}`}>
                      {result.intent}
                    </div>
                    <p className="diag-desc">
                      {result.intent === 'Both'
                        ? 'This query links both epics. Searching concurrently across both datasets without scalar filters.'
                        : `Identified exclusive reference to ${result.intent}. Completely bypassed opposing epic segments to eliminate cross-source noise.`}
                    </p>
                  </div>

                  <h4 className="diag-section-title">Retrieval Latency Profile</h4>
                  <div className="diag-grid">
                    <div className="diag-card">
                      <span className="diag-label">Pipeline Latency:</span>
                      <div className="diag-val">{result.latency}s</div>
                      <span className="diag-unit">Full generation roundtrip time</span>
                    </div>
                    <div className="diag-card">
                      <span className="diag-label">Search Strategy:</span>
                      <div className="diag-val text-sm">Hybrid Sparse-Subword</div>
                      <span className="diag-unit">
                        {backendStats?.search_mode || 'BM25 + Char-TFIDF + RRF Fusion'}
                      </span>
                    </div>
                  </div>

                  <h4 className="diag-section-title">End-to-End Flow Graph</h4>
                  <div className="topology-flow">
                    <div className="flow-step">
                      <span className="step-num">1</span>
                      <div className="flow-step-text">
                        <span className="step-name">Tamil Tokenizer</span>
                        <span className="step-details">Bilingual Expansion</span>
                      </div>
                    </div>
                    <div className="flow-arrow" aria-hidden="true">➡️</div>
                    <div className="flow-step active">
                      <span className="step-num">2</span>
                      <div className="flow-step-text">
                        <span className="step-name">Intent Router</span>
                        <span className="step-details">{result.intent} Mode</span>
                      </div>
                    </div>
                    <div className="flow-arrow" aria-hidden="true">➡️</div>
                    <div className="flow-step">
                      <span className="step-num">3</span>
                      <div className="flow-step-text">
                        <span className="step-name">Hybrid Retriever</span>
                        <span className="step-details">RRF Fusion (k={k})</span>
                      </div>
                    </div>
                    <div className="flow-arrow" aria-hidden="true">➡️</div>
                    <div className="flow-step">
                      <span className="step-num">4</span>
                      <div className="flow-step-text">
                        <span className="step-name">Multi-Signal Rerank</span>
                        <span className="step-details">Entity + Subword</span>
                      </div>
                    </div>
                    <div className="flow-arrow" aria-hidden="true">➡️</div>
                    <div className="flow-step">
                      <span className="step-num">5</span>
                      <div className="flow-step-text">
                        <span className="step-name">Gemini Synthesis</span>
                        <span className="step-details">Grounded Citations</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      </main>

      <footer className="main-footer">
        <p>Twin Epics Scholar RAG — Source-Aware Retrieval for Silappatikaram &amp; Manimegalai</p>
        <p className="footer-links">NCVPRIPG 2026 • Paper ID 277</p>
      </footer>
    </div>
  );
}
