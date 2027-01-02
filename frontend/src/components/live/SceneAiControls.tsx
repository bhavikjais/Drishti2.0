import { useState } from "react";
import { MessageCircleQuestion, Sparkles } from "lucide-react";
import { ApiError } from "../../api/client";
import { liveApi, type SceneStatus } from "../../api/live";

const STATE_TEXT: Record<SceneStatus["state"], string> = {
  missing: "not installed", off: "off", loading: "loading the model…", ready: "on", busy: "answering…", restarting: "restarting",
};

/** The on/off switch for the on-device scene model, and the question button. */
export function SceneAiControls({ status, onStatus, onAsk, canAsk }: {
  status: SceneStatus;
  onStatus: (status: SceneStatus) => void;
  onAsk: () => void;
  canAsk: boolean;
}) {
  const [error, setError] = useState<string | null>(null);

  async function toggle(enabled: boolean) {
    setError(null);
    try {
      onStatus(await liveApi.setSceneEnabled(enabled));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not change Scene AI.");
    }
  }

  const note = error ?? (status.state === "missing" || status.state === "restarting" ? status.message : null);
  return (
    <div className="flex flex-col gap-1.5 rounded border border-border-1 bg-bg-1 px-3 py-2 text-[12px]">
      <div className="flex flex-wrap items-center gap-2">
        <Sparkles size={14} className="text-accent-blue" />
        <span className="text-text-secondary">Scene AI: {STATE_TEXT[status.state]}</span>
        <label className="ml-2 flex items-center gap-1.5 text-text-tertiary">
          <input
            type="checkbox"
            checked={status.enabled}
            disabled={!status.available}
            onChange={(e) => void toggle(e.target.checked)}
          />
          describe alerts and answer questions
        </label>
        <button
          onClick={onAsk}
          disabled={!status.enabled || !canAsk}
          title={status.enabled ? "Ask about the picture on screen now" : "Switch Scene AI on first"}
          className="ml-auto flex items-center gap-1.5 rounded border border-border-2 px-2.5 py-1 text-text-secondary hover:bg-bg-3 hover:text-text-primary disabled:opacity-40"
        >
          <MessageCircleQuestion size={12} /> Ask about this scene
        </button>
      </div>
      {note && <div className={error ? "text-accent-red" : "text-text-tertiary"}>{note}</div>}
    </div>
  );
}
