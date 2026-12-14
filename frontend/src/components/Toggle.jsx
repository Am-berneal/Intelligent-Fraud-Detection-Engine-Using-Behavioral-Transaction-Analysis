export default function Toggle({ icon, label, checked, onChange }) {
  return (
    <label
      className={`flex items-center justify-between gap-4 w-full px-4 py-3.5 rounded-md border cursor-pointer transition-all duration-state-change ease-state-change ${
        checked
          ? "bg-electric-blue/10 border-electric-blue/40 shadow-[0_0_0_1px_rgba(37,99,235,0.15)]"
          : "bg-navy-input border-navy-border hover:border-dark-outline"
      }`}
    >
      <div className="flex items-center gap-3">
        <span
          className={`material-symbols-outlined text-[18px] transition-colors duration-state-change ease-state-change ${
            checked ? "text-dark-primary" : "text-dark-on-surface-variant"
          }`}
          aria-hidden="true"
        >
          {icon}
        </span>
        <span className="font-body text-body-md text-dark-on-surface">{label}</span>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-state-change ease-state-change focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-dark-primary ${
          checked ? "bg-electric-blue shadow-[0_0_10px_rgba(37,99,235,0.6)]" : "bg-navy-border"
        }`}
      >
        <span
          aria-hidden="true"
          className={`pointer-events-none inline-block h-5 w-5 rounded-full shadow transition-transform duration-state-change ease-state-change ${
            checked ? "translate-x-5 bg-on-electric-blue" : "translate-x-0 bg-dark-on-surface"
          }`}
        />
      </button>
    </label>
  );
}
