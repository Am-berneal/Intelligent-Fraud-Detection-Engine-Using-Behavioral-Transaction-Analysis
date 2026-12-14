import { useState, useEffect, useCallback } from "react";
import { getLedger, verifyLedger, getModelLedger, verifyModelLedger } from "../lib/api.js";

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleString([], { dateStyle: "medium", timeStyle: "medium" });
}

function shortHash(hash) {
  if (!hash) return "";
  return `${hash.slice(0, 10)}…${hash.slice(-8)}`;
}

function VerifyBadge({ verifying, result }) {
  if (verifying) {
    return (
      <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-navy-input border border-navy-border text-dark-on-surface-variant">
        <span className="h-3.5 w-3.5 rounded-full border-2 border-dark-on-surface-variant/40 border-t-dark-on-surface-variant animate-spin" aria-hidden="true" />
        <span className="font-label text-label-sm">Verifying…</span>
      </span>
    );
  }

  if (!result) return null;

  if (result.valid) {
    return (
      <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-success/15 border border-success/40 text-success">
        <span className="material-symbols-outlined text-[16px]" style={{ fontVariationSettings: "'FILL' 1" }} aria-hidden="true">
          verified
        </span>
        <span className="font-label text-label-sm">Chain intact ({result.block_count} blocks)</span>
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-dark-error/15 border border-dark-error/40 text-dark-error">
      <span className="material-symbols-outlined text-[16px]" style={{ fontVariationSettings: "'FILL' 1" }} aria-hidden="true">
        gpp_bad
      </span>
      <span className="font-label text-label-sm">Tampering detected</span>
    </span>
  );
}

function FraudBlock({ block }) {
  return (
    <li className="bg-navy-card border border-navy-border rounded-md p-gutter-lg shadow-xl flex flex-col gap-gutter-sm">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-dark-error/15 border border-dark-error/40 text-dark-error font-mono text-mono-sm">
            {block.index}
          </span>
          <span className="font-label text-label-md text-dark-on-surface">Block #{block.index}</span>
        </div>
        <span className="font-mono text-mono-sm text-dark-on-surface-variant">{fmtTime(block.timestamp)}</span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-gutter-sm text-dark-on-surface-variant">
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Amount</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">
            ₹{Number(block.data.amount).toLocaleString("en-IN")}
          </span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Risk</span>
          <span className="font-mono text-mono-sm text-dark-error tabular-nums">{block.data.risk_level}</span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Probability</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">
            {(block.data.fraud_probability * 100).toFixed(1)}%
          </span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Signals</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">
            {block.data.flagged_signals?.length ?? 0}
          </span>
        </div>
      </div>

      <div className="flex flex-col gap-1 pt-2 border-t border-navy-border/60">
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm text-dark-on-surface-variant w-20 shrink-0">Hash</span>
          <span className="font-mono text-mono-sm text-dark-primary truncate">{shortHash(block.hash)}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm text-dark-on-surface-variant w-20 shrink-0">Prev hash</span>
          <span className="font-mono text-mono-sm text-dark-on-surface-variant truncate">{shortHash(block.previous_hash)}</span>
        </div>
      </div>
    </li>
  );
}

function ModelBlock({ block }) {
  const d = block.data;
  return (
    <li className="bg-navy-card border border-navy-border rounded-md p-gutter-lg shadow-xl flex flex-col gap-gutter-sm">
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-electric-blue/15 border border-electric-blue/40 text-dark-primary font-mono text-mono-sm">
            {block.index}
          </span>
          <span className="font-label text-label-md text-dark-on-surface">Training run #{block.index}</span>
        </div>
        <span className="font-mono text-mono-sm text-dark-on-surface-variant">{fmtTime(block.timestamp)}</span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-gutter-sm text-dark-on-surface-variant">
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Dataset size</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{d.dataset_size}</span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">Fraud rate</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{(d.fraud_rate * 100).toFixed(1)}%</span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">CV accuracy</span>
          <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{(d.cv_metrics_mean?.accuracy * 100).toFixed(1)}%</span>
        </div>
        <div className="flex flex-col gap-0.5">
          <span className="font-label text-label-sm">CV PR-AUC</span>
          <span className="font-mono text-mono-sm text-success tabular-nums">{(d.cv_metrics_mean?.average_precision * 100).toFixed(1)}%</span>
        </div>
      </div>

      <div className="flex flex-col gap-1 text-dark-on-surface-variant">
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm w-28 shrink-0">Hyperparams</span>
          <span className="font-mono text-mono-sm text-dark-on-surface">
            n_estimators={d.hyperparameters?.n_estimators}, max_depth={d.hyperparameters?.max_depth}, min_samples_leaf={d.hyperparameters?.min_samples_leaf}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm w-28 shrink-0">Top features</span>
          <span className="font-mono text-mono-sm text-dark-on-surface">{d.top_features?.join(", ")}</span>
        </div>
      </div>

      <div className="flex flex-col gap-1 pt-2 border-t border-navy-border/60">
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm text-dark-on-surface-variant w-20 shrink-0">Hash</span>
          <span className="font-mono text-mono-sm text-dark-primary truncate">{shortHash(block.hash)}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="font-label text-label-sm text-dark-on-surface-variant w-20 shrink-0">Prev hash</span>
          <span className="font-mono text-mono-sm text-dark-on-surface-variant truncate">{shortHash(block.previous_hash)}</span>
        </div>
      </div>
    </li>
  );
}

const VIEWS = [
  { id: "fraud", label: "Fraud Records", icon: "receipt_long" },
  { id: "model", label: "Model Training", icon: "model_training" },
];

export default function Ledger({ apiUrl }) {
  const [view, setView] = useState("fraud"); // "fraud" | "model"
  const [chain, setChain] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState(null);

  const loadChain = useCallback(async () => {
    setLoading(true);
    setError(null);
    setVerifyResult(null);
    try {
      const data = view === "fraud" ? await getLedger(apiUrl) : await getModelLedger(apiUrl);
      setChain(data.chain || []);
    } catch (err) {
      setError(err.message || "Failed to load ledger");
    } finally {
      setLoading(false);
    }
  }, [apiUrl, view]);

  useEffect(() => {
    loadChain();
  }, [loadChain]);

  async function handleVerify() {
    setVerifying(true);
    setVerifyResult(null);
    try {
      const data = view === "fraud" ? await verifyLedger(apiUrl) : await verifyModelLedger(apiUrl);
      setVerifyResult(data);
    } catch (err) {
      setError(err.message || "Failed to verify ledger");
    } finally {
      setVerifying(false);
    }
  }

  const blocks = chain.filter((b) => b.index !== 0);
  const isFraud = view === "fraud";

  return (
    <div className="max-w-6xl mx-auto flex flex-col gap-gutter-lg">
      <header className="flex flex-col sm:flex-row sm:items-center justify-between gap-gutter-md pb-gutter-sm border-b border-navy-border">
        <div className="flex items-center gap-gutter-md">
          <div className="relative w-11 h-11 shrink-0 rounded-md bg-electric-blue/15 border border-electric-blue/30 flex items-center justify-center text-dark-primary">
            <div className="absolute inset-0 rounded-md animate-glow-pulse" aria-hidden="true" />
            <span className="material-symbols-outlined text-[24px]" style={{ fontVariationSettings: "'FILL' 1" }} aria-hidden="true">
              link
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <h1 className="font-headline text-headline-lg text-dark-on-surface text-balance">Audit Ledger</h1>
            <p className="font-body text-body-md text-dark-on-surface-variant text-pretty">
              {isFraud
                ? "Tamper-evident hash chain of every HIGH-risk transaction"
                : "Tamper-evident hash chain of every model training run (provenance & governance)"}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <VerifyBadge verifying={verifying} result={verifyResult} />
          <button
            type="button"
            onClick={handleVerify}
            disabled={verifying}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-electric-blue hover:bg-electric-blue-hover disabled:opacity-60 text-on-electric-blue font-label text-label-sm shadow-lg shadow-electric-blue/25 transition-all duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-[16px]" aria-hidden="true">fact_check</span>
            Verify integrity
          </button>
          <button
            type="button"
            onClick={loadChain}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md bg-navy-card border border-navy-border hover:border-dark-outline text-dark-on-surface-variant font-label text-label-sm transition-colors duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-[16px]" aria-hidden="true">refresh</span>
            Refresh
          </button>
        </div>
      </header>

      <div className="inline-flex items-center gap-1 self-start p-1 rounded-md bg-navy-card border border-navy-border">
        {VIEWS.map((v) => (
          <button
            key={v.id}
            type="button"
            onClick={() => setView(v.id)}
            className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded font-label text-label-sm transition-colors duration-state-change ease-state-change ${
              view === v.id
                ? "bg-electric-blue text-on-electric-blue shadow-[0_0_14px_rgba(37,99,235,0.4)]"
                : "text-dark-on-surface-variant hover:text-dark-on-surface"
            }`}
          >
            <span className="material-symbols-outlined text-[16px]" aria-hidden="true">{v.icon}</span>
            {v.label}
          </button>
        ))}
      </div>

      {verifyResult && !verifyResult.valid && verifyResult.problems?.length > 0 && (
        <div className="flex flex-col gap-1.5 rounded-md bg-dark-error/10 border border-dark-error/30 px-4 py-3">
          {verifyResult.problems.map((p, i) => (
            <p key={i} className="font-mono text-mono-sm text-dark-error">{p}</p>
          ))}
        </div>
      )}

      {error && (
        <p className="font-body text-body-md text-dark-error">{error}</p>
      )}

      {loading ? (
        <p className="font-body text-body-md text-dark-on-surface-variant text-center py-10">Loading ledger…</p>
      ) : blocks.length === 0 ? (
        <div className="flex flex-col items-center gap-2 border border-dashed border-navy-border rounded-md py-14 text-center">
          <span className="material-symbols-outlined text-[28px] text-dark-on-surface-variant" aria-hidden="true">search_insights</span>
          <p className="font-body text-body-md text-dark-on-surface-variant">
            {isFraud
              ? "No HIGH-risk transactions recorded yet. Run a check that scores HIGH to see a block appear here."
              : "No training runs recorded yet. Restart the backend (python Code.py) to log a training event."}
          </p>
        </div>
      ) : (
        <ol className="flex flex-col gap-gutter-md">
          {blocks
            .slice()
            .reverse()
            .map((block) =>
              isFraud ? <FraudBlock key={block.index} block={block} /> : <ModelBlock key={block.index} block={block} />
            )}
        </ol>
      )}
    </div>
  );
}
