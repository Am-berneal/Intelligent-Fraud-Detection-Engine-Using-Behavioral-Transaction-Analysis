const CIRCUMFERENCE = 2 * Math.PI * 13; // ~81.68

const RISK_META = {
  HIGH: {
    pillBg: "bg-dark-error text-dark-on-error",
    ring: "text-dark-error",
    icon: "gpp_maybe",
    label: "HIGH RISK",
    glow: "shadow-[0_0_32px_-8px_rgba(255,180,171,0.35)]",
    pulse: "animate-soft-pulse",
  },
  MEDIUM: {
    pillBg: "bg-warning text-on-warning",
    ring: "text-warning",
    icon: "warning",
    label: "MEDIUM RISK",
    glow: "shadow-[0_0_32px_-8px_rgba(245,158,11,0.3)]",
    pulse: "",
  },
  LOW: {
    pillBg: "bg-success text-on-success",
    ring: "text-success",
    icon: "verified_user",
    label: "LOW RISK",
    glow: "shadow-[0_0_32px_-8px_rgba(16,185,129,0.3)]",
    pulse: "",
  },
};

function LegendPill({ tier, active }) {
  const styles = {
    MEDIUM: "border-warning/40 bg-warning/15 text-warning",
    LOW: "border-success/40 bg-success/15 text-success",
  };
  return (
    <span
      className={`inline-flex items-center px-2.5 py-1 rounded-full border font-label text-label-sm transition-opacity duration-state-change ease-state-change ${styles[tier]} ${
        active ? "opacity-100" : "opacity-40"
      }`}
    >
      {tier} RISK
    </span>
  );
}

export default function ResultCard({ result, txnId, error }) {
  if (error) {
    return (
      <article className="w-full bg-navy-card border border-navy-border rounded-md p-card-pad shadow-2xl flex flex-col gap-gutter-md animate-fade-in-up">
        <header className="flex items-center gap-gutter-md pb-gutter-sm border-b border-navy-border">
          <div className="w-11 h-11 shrink-0 rounded-md bg-dark-error/15 border border-dark-error/30 flex items-center justify-center text-dark-error">
            <span className="material-symbols-outlined text-[22px]" aria-hidden="true">error</span>
          </div>
          <div>
            <h2 className="font-headline text-headline-md text-dark-on-surface">Assessment Failed</h2>
            <p className="font-body text-body-md text-dark-on-surface-variant">Could not reach the fraud detection API</p>
          </div>
        </header>
        <p className="font-body text-body-md text-dark-error">{error}</p>
      </article>
    );
  }

  if (!result) {
    return (
      <article className="w-full bg-navy-card/60 border border-dashed border-navy-border rounded-md p-card-pad flex flex-col items-center text-center gap-3">
        <div className="w-11 h-11 shrink-0 rounded-md bg-navy-input border border-navy-border flex items-center justify-center text-dark-on-surface-variant">
          <span className="material-symbols-outlined text-[20px]" aria-hidden="true">search_insights</span>
        </div>
        <p className="font-body text-body-md text-dark-on-surface-variant max-w-[280px]">
          Submit a transaction above to see its fraud risk assessment here.
        </p>
      </article>
    );
  }

  const level = result.risk_level; // "HIGH" | "MEDIUM" | "LOW"
  const meta = RISK_META[level];
  const t = result.transaction;
  const prob = result.fraud_percentage;
  const offset = CIRCUMFERENCE * (1 - prob / 100);

  return (
    <article
      aria-live="polite"
      className={`w-full bg-navy-card border border-navy-border rounded-md p-card-pad shadow-2xl ${meta.glow} flex flex-col gap-gutter-lg animate-fade-in-up`}
    >
      <header className="flex flex-col gap-gutter-md pb-gutter-md border-b border-navy-border">
        <div className="flex items-center justify-between gap-gutter-md">
          <span className="font-label text-label-md text-dark-on-surface-variant">Assessment Outcome</span>
          <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{txnId}</span>
        </div>

        <div className="flex items-center justify-between gap-gutter-md flex-wrap">
          <div className={`inline-flex items-center gap-2.5 px-4 py-2 rounded-full shadow-sm ${meta.pillBg} ${meta.pulse}`}>
            <span
              className="material-symbols-outlined text-[20px]"
              style={{ fontVariationSettings: "'FILL' 1" }}
              aria-hidden="true"
            >
              {meta.icon}
            </span>
            <span className="font-label text-label-lg tracking-wide">{meta.label}</span>
          </div>

          <div className="flex items-center gap-2" role="group" aria-label="Other risk tiers">
            {level !== "MEDIUM" && <LegendPill tier="MEDIUM" active={false} />}
            {level !== "LOW" && <LegendPill tier="LOW" active={false} />}
          </div>
        </div>

        {result.recommended_action && (
          <div className="flex items-center gap-2">
            <span className="material-symbols-outlined text-[16px] text-dark-on-surface-variant" aria-hidden="true">
              policy
            </span>
            <span className="font-label text-label-md text-dark-on-surface">{result.recommended_action}</span>
          </div>
        )}
      </header>

      <dl className="flex flex-col gap-3.5">
        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Fraud probability</dt>
          <dd className="flex items-center gap-3">
            <svg className="w-7 h-7 -rotate-90" viewBox="0 0 32 32" aria-hidden="true">
              <circle cx="16" cy="16" r="13" fill="none" stroke="currentColor" strokeWidth="2.5" className="text-navy-border" />
              <circle
                cx="16"
                cy="16"
                r="13"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeDasharray={CIRCUMFERENCE.toFixed(2)}
                strokeDashoffset={offset.toFixed(2)}
                className={`ring-grow transition-colors duration-state-change ease-state-change ${meta.ring}`}
              />
            </svg>
            <span className="font-mono text-mono-lg text-dark-on-surface tabular-nums">{prob}%</span>
          </dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Amount</dt>
          <dd className="font-mono text-mono-lg text-dark-on-surface tabular-nums">
            ₹{t.amount.toLocaleString("en-IN")}
          </dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Night-time</dt>
          <dd className="font-label text-label-md text-dark-on-surface">{t.is_night ? "Yes" : "No"}</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">New device</dt>
          <dd className="font-label text-label-md text-dark-on-surface">{t.new_device ? "Yes" : "No"}</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">VPN</dt>
          <dd className="font-label text-label-md text-dark-on-surface">{t.vpn ? "Yes" : "No"}</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Failed logins</dt>
          <dd className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{t.failed_login_attempts}</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Account age</dt>
          <dd className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{t.account_age_days} days</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">IP reputation risk</dt>
          <dd className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{t.ip_risk_score}</dd>
        </div>

        <div className="border-t border-navy-border/60" />

        <div className="flex items-center justify-between gap-4 py-1">
          <dt className="font-body text-body-md text-dark-on-surface-variant">Disposable email</dt>
          <dd className="font-label text-label-md text-dark-on-surface">{t.email_is_disposable ? "Yes" : "No"}</dd>
        </div>
      </dl>

      {result.flagged_signals && result.flagged_signals.length > 0 && (
        <div className="rounded-md bg-navy-input border border-navy-border p-4 flex flex-col gap-2">
          <span className="font-label text-label-sm text-dark-on-surface-variant flex items-center gap-1.5">
            <span className="material-symbols-outlined text-[15px]" aria-hidden="true">flag</span>
            Flagged signals
          </span>
          <ul className="flex flex-col gap-1.5">
            {result.flagged_signals.map((signal) => (
              <li key={signal} className="font-body text-body-md text-dark-on-surface flex items-start gap-2">
                <span className={`mt-1.5 h-1.5 w-1.5 rounded-full shrink-0 ${meta.ring.replace("text-", "bg-")}`} />
                {signal}
              </li>
            ))}
          </ul>
        </div>
      )}

      <footer className="flex items-center justify-between pt-gutter-sm border-t border-navy-border text-dark-on-surface-variant">
        <div className="flex items-center gap-1.5">
          <span className="material-symbols-outlined text-[14px]" aria-hidden="true">verified_user</span>
          <span className="font-label text-label-sm">256-bit encrypted scoring</span>
        </div>
        <span className="font-mono text-mono-sm tabular-nums">MODEL v2.4</span>
      </footer>
    </article>
  );
}
