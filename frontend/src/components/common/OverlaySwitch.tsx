import { PersonStanding, Square } from "lucide-react";
import type { OverlayMode } from "../../api/types";

const OPTIONS: { mode: OverlayMode; label: string; icon: typeof Square; title: string }[] = [
  { mode: "outline", label: "Outline", icon: PersonStanding, title: "Trace each person's shape" },
  { mode: "box", label: "Box", icon: Square, title: "Draw a box around each person (faster)" },
];

export function OverlaySwitch({ value, onChange, disabled }: {
  value: OverlayMode;
  onChange: (mode: OverlayMode) => void;
  disabled?: boolean;
}) {
  return (
    <div role="group" aria-label="How people are drawn" className="flex shrink-0 overflow-hidden rounded border border-border-2">
      {OPTIONS.map(({ mode, label, icon: Icon, title }) => (
        <button
          key={mode}
          type="button"
          title={title}
          aria-pressed={value === mode}
          disabled={disabled}
          onClick={() => value !== mode && onChange(mode)}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 text-[12px] disabled:opacity-50 ${
            value === mode
              ? "bg-accent-blue/15 font-semibold text-text-primary"
              : "text-text-secondary hover:bg-bg-3 hover:text-text-primary"
          }`}
        >
          <Icon size={12} /> {label}
        </button>
      ))}
    </div>
  );
}
