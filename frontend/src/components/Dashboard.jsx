import { getStats, getDistribution } from "../lib/history.js";

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

const RISK_CHIP = {
  HIGH: "bg-dark-error/15 border border-dark-error/40 text-dark-error",
  MEDIUM: "bg-warning/15 border border-warning/40 text-warning",
  LOW: "bg-success/15 border border-success/40 text-success",
};

function StatCard({ label, icon, iconColor, accent, value, suffix }) {
  return (
    <article className="group relative h-full overflow-hidden bg-navy-card border border-navy-border rounded-md p-gutter-lg shadow-xl flex flex-col justify-between gap-3 transition-all duration-300 hover:-translate-y-1 hover:border-dark-outline hover:shadow-2xl">
      <div className={`absolute inset-x-0 top-0 h-[3px] ${accent} opacity-80`} aria-hidden="true" />
      <div
        className={`pointer-events-none absolute -right-6 -top-6 w-20 h-20 rounded-full ${accent} opacity-0 blur-2xl transition-opacity duration-300 group-hover:opacity-20`}
        aria-hidden="true"
      />
      <div className="flex items-center justify-between gap-2">
        <span className="font-label text-label-md text-dark-on-surface-variant">{label}</span>
        <span className={`material-symbols-outlined text-[18px] ${iconColor}`} aria-hidden="true">
          {icon}
        </span>
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-headline text-display-lg-mobile text-dark-on-surface tabular-nums">{value}</span>
        {suffix && <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{suffix}</span>}
      </div>
    </article>
  );
}

export default function Dashboard({ history }) {
  const stats = getStats(history);
  const dist = getDistribution(history);
  const recent = history.slice(0, 6);

  return (
    <div className="max-w-6xl mx-auto flex flex-col gap-gutter-lg">
      <header className="flex flex-col sm:flex-row sm:items-center justify-between gap-gutter-md pb-gutter-sm border-b border-navy-border">
        <div className="flex items-center gap-gutter-md">
          <div className="relative w-11 h-11 shrink-0 rounded-md bg-electric-blue/15 border border-electric-blue/30 flex items-center justify-center text-dark-primary">
            <div className="absolute inset-0 rounded-md animate-glow-pulse" aria-hidden="true" />
            <span
              className="material-symbols-outlined text-[24px]"
              style={{ fontVariationSettings: "'FILL' 1" }}
              aria-hidden="true"
            >
              shield
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <h1 className="font-headline text-headline-lg text-dark-on-surface text-balance">Fraud Analytics</h1>
            <p className="font-body text-body-md text-dark-on-surface-variant text-pretty">
              Real-time transaction monitoring &amp; risk distribution
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-navy-card border border-navy-border text-dark-on-surface-variant">
            <span className="material-symbols-outlined text-[16px] text-dark-primary" aria-hidden="true">schedule</span>
            <span className="font-label text-label-sm">This session</span>
          </span>
          <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-navy-card border border-navy-border text-dark-on-surface">
            <span
              className="material-symbols-outlined text-[16px] text-success"
              style={{ fontVariationSettings: "'FILL' 1" }}
              aria-hidden="true"
            >
              verified_user
            </span>
            <span className="font-label text-label-sm">MODEL v2.4</span>
          </span>
        </div>
      </header>

      <section aria-label="Key fraud metrics" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter-md items-stretch">
        <StatCard label="Transactions Checked" icon="receipt_long" iconColor="text-dark-primary" accent="bg-electric-blue" value={stats.total} />
        <StatCard label="Fraud Flagged" icon="gpp_maybe" iconColor="text-dark-error" accent="bg-dark-error" value={stats.flagged} />
        <StatCard label="Fraud Rate %" icon="percent" iconColor="text-warning" accent="bg-warning" value={`${stats.fraudRate.toFixed(2)}%`} />
        <StatCard label="Avg Risk Score" icon="speed" iconColor="text-dark-primary" accent="bg-success" value={stats.avgRisk.toFixed(1)} suffix="/ 100" />
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-stretch">
        <article className="lg:col-span-5 h-full bg-navy-card border border-navy-border rounded-md p-gutter-lg shadow-2xl flex flex-col justify-between gap-gutter-lg">
          <header className="flex flex-col gap-1">
            <h2 className="font-headline text-headline-md text-dark-on-surface">Risk Level Distribution</h2>
            <p className="font-body text-body-md text-dark-on-surface-variant">Share of scored transactions by risk tier</p>
          </header>

          {history.length === 0 ? (
            <p className="font-body text-body-md text-dark-on-surface-variant text-center py-8">
              No checks yet this session.
            </p>
          ) : (
            <div className="flex-1 flex flex-col justify-end gap-4 pt-4">
              <div className="grid grid-cols-3 gap-gutter-md items-end h-56 px-2 pt-6 pb-2 border-b border-navy-border">
                <div className="flex flex-col items-center justify-end gap-2 h-full">
                  <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{dist.low.pct.toFixed(1)}%</span>
                  <div
                    className="bar-grow w-full max-w-[64px] rounded-t-md bg-success shadow-[0_0_16px_-2px_rgba(16,185,129,0.5)]"
                    style={{ height: `${Math.max(dist.low.pct, 2)}%` }}
                  />
                </div>
                <div className="flex flex-col items-center justify-end gap-2 h-full">
                  <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{dist.medium.pct.toFixed(1)}%</span>
                  <div
                    className="bar-grow w-full max-w-[64px] rounded-t-md bg-warning shadow-[0_0_16px_-2px_rgba(245,158,11,0.5)]"
                    style={{ height: `${Math.max(dist.medium.pct, 2)}%` }}
                  />
                </div>
                <div className="flex flex-col items-center justify-end gap-2 h-full">
                  <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">{dist.high.pct.toFixed(1)}%</span>
                  <div
                    className="bar-grow w-full max-w-[64px] rounded-t-md bg-dark-error shadow-[0_0_16px_-2px_rgba(255,180,171,0.5)]"
                    style={{ height: `${Math.max(dist.high.pct, 2)}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-gutter-md text-center">
                <div className="flex flex-col gap-0.5">
                  <span className="font-label text-label-md text-success">Low</span>
                  <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{dist.low.count}</span>
                </div>
                <div className="flex flex-col gap-0.5">
                  <span className="font-label text-label-md text-warning">Medium</span>
                  <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{dist.medium.count}</span>
                </div>
                <div className="flex flex-col gap-0.5">
                  <span className="font-label text-label-md text-dark-error">High</span>
                  <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{dist.high.count}</span>
                </div>
              </div>
            </div>
          )}
        </article>

        <article className="lg:col-span-7 h-full bg-navy-card border border-navy-border rounded-md p-gutter-lg shadow-2xl flex flex-col gap-gutter-md">
          <header className="flex items-center justify-between gap-4">
            <div className="flex flex-col gap-1">
              <h2 className="font-headline text-headline-md text-dark-on-surface">Recent Checks</h2>
              <p className="font-body text-body-md text-dark-on-surface-variant">Latest real-time scoring evaluations</p>
            </div>
            <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{recent.length} latest</span>
          </header>

          {recent.length === 0 ? (
            <p className="font-body text-body-md text-dark-on-surface-variant py-8 text-center">
              Run a transaction check to see it here.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-navy-border text-dark-on-surface-variant">
                    <th scope="col" className="py-3 pr-4">
                      <span className="font-label text-label-sm">Time</span>
                    </th>
                    <th scope="col" className="py-3 px-4">
                      <span className="font-label text-label-sm">Amount</span>
                    </th>
                    <th scope="col" className="py-3 px-4">
                      <span className="font-label text-label-sm">Risk Level</span>
                    </th>
                    <th scope="col" className="py-3 pl-4 text-right">
                      <span className="font-label text-label-sm">Result</span>
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-navy-border/60">
                  {recent.map((h) => (
                    <tr key={h.id} className="transition-colors duration-150 hover:bg-navy-input/60">
                      <td className="py-3.5 pr-4">
                        <span className="font-mono text-mono-sm text-dark-on-surface-variant tabular-nums">{fmtTime(h.time)}</span>
                      </td>
                      <td className="py-3.5 px-4">
                        <span className="font-mono text-mono-sm text-dark-on-surface tabular-nums">
                          ₹{h.amount.toLocaleString("en-IN")}
                        </span>
                      </td>
                      <td className="py-3.5 px-4">
                        <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full font-label text-label-sm ${RISK_CHIP[h.risk_level]}`}>
                          {h.risk_level}
                        </span>
                      </td>
                      <td className="py-3.5 pl-4 text-right">
                        <span className="font-label text-label-md text-dark-on-surface">{h.outcome}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </article>
      </section>
    </div>
  );
}
