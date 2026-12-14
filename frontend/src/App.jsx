import { useState } from "react";
import FraudCheckForm from "./components/FraudCheckForm.jsx";
import ResultCard from "./components/ResultCard.jsx";
import Dashboard from "./components/Dashboard.jsx";
import Ledger from "./components/Ledger.jsx";
import { checkTransaction } from "./lib/api.js";
import { loadHistory, recordCheck } from "./lib/history.js";

const TABS = ["check", "dashboard", "ledger"];

export default function App() {
  const [tab, setTab] = useState("check"); // "check" | "dashboard" | "ledger"
  const [apiUrl, setApiUrl] = useState("http://127.0.0.1:5000");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [txnId, setTxnId] = useState(null);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState(loadHistory());

  async function handleSubmit(payload) {
    setLoading(true);
    setError(null);

    try {
      const data = await checkTransaction(apiUrl, payload);
      const entry = recordCheck(data);
      setResult(data);
      setTxnId(entry.id);
      setHistory(loadHistory());
    } catch (err) {
      setResult(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="relative min-h-screen w-full overflow-hidden">
      {/* Ambient background glows */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-40 -left-40 w-[480px] h-[480px] rounded-full bg-electric-blue/20 blur-[120px]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-40 -right-40 w-[480px] h-[480px] rounded-full bg-success/10 blur-[120px]"
      />

      <main className="relative min-h-screen w-full flex flex-col items-center p-page-margin md:p-gutter-xl">
        <div className="flex items-center gap-2.5 mb-gutter-md">
          <span className="relative flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-success opacity-75" />
            <span className="relative inline-flex rounded-full h-2 w-2 bg-success" />
          </span>
          <span className="font-label text-label-sm text-dark-on-surface-variant tracking-wide">
            LIVE SCORING ENGINE
          </span>
        </div>

        <nav
          className="relative flex items-center p-1 rounded-md bg-navy-card border border-navy-border mb-gutter-xl shadow-lg shadow-black/20"
          aria-label="Primary"
        >
          <div
            className="absolute top-1 bottom-1 w-[calc((100%-8px)/3)] rounded bg-electric-blue shadow-[0_0_20px_rgba(37,99,235,0.5)] transition-transform duration-state-change ease-state-change"
            style={{ transform: `translateX(${TABS.indexOf(tab) * 100}%)` }}
            aria-hidden="true"
          />
          <button
            type="button"
            onClick={() => setTab("check")}
            className={`relative z-10 flex-1 px-5 py-2 rounded font-label text-label-sm text-center whitespace-nowrap transition-colors duration-state-change ease-state-change ${
              tab === "check" ? "text-on-electric-blue" : "text-dark-on-surface-variant hover:text-dark-on-surface"
            }`}
          >
            Check Transaction
          </button>
          <button
            type="button"
            onClick={() => setTab("dashboard")}
            className={`relative z-10 flex-1 px-5 py-2 rounded font-label text-label-sm text-center whitespace-nowrap transition-colors duration-state-change ease-state-change ${
              tab === "dashboard" ? "text-on-electric-blue" : "text-dark-on-surface-variant hover:text-dark-on-surface"
            }`}
          >
            Analytics
          </button>
          <button
            type="button"
            onClick={() => setTab("ledger")}
            className={`relative z-10 flex-1 px-5 py-2 rounded font-label text-label-sm text-center whitespace-nowrap transition-colors duration-state-change ease-state-change ${
              tab === "ledger" ? "text-on-electric-blue" : "text-dark-on-surface-variant hover:text-dark-on-surface"
            }`}
          >
            Audit Ledger
          </button>
        </nav>

        {tab === "check" && (
          <div key="check" className="w-full max-w-[460px] flex flex-col gap-gutter-lg animate-fade-in-up">
            <FraudCheckForm apiUrl={apiUrl} setApiUrl={setApiUrl} onSubmit={handleSubmit} loading={loading} />
            <ResultCard result={result} txnId={txnId} error={error} />
          </div>
        )}

        {tab === "dashboard" && (
          <div key="dashboard" className="w-full animate-fade-in-up">
            <Dashboard history={history} />
          </div>
        )}

        {tab === "ledger" && (
          <div key="ledger" className="w-full animate-fade-in-up">
            <Ledger apiUrl={apiUrl} />
          </div>
        )}
      </main>
    </div>
  );
}
