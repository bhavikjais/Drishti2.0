import { useEffect, useState } from "react";
import { LoaderCircle, Send } from "lucide-react";
import { ApiError } from "../../api/client";
import { evidenceAssetUrl, liveApi, type SceneAnswer } from "../../api/live";
import { Modal } from "../common/Modal";

const MAX_QUESTION = 300;

/** What the operator is asking about: the picture on screen now, or the one
 * saved with an alert. */
export interface SceneSubject {
  cameraId: string;
  title: string;
  bundleId?: string;
}

export function AskSceneDialog({ subject, onClose }: { subject: SceneSubject; onClose: () => void }) {
  const { cameraId, bundleId, title } = subject;
  const [frameId, setFrameId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answers, setAnswers] = useState<SceneAnswer[]>([]);

  // Freeze the live picture once, so every question here is about the same one.
  useEffect(() => {
    if (bundleId) return;
    let current = true;
    liveApi.freezeFrame(cameraId)
      .then((r) => current && setFrameId(r.frame_id))
      .catch((err) => current && setError(err instanceof ApiError ? err.message : "Could not take the picture."));
    return () => {
      current = false;
    };
  }, [cameraId, bundleId]);

  const image = bundleId
    ? evidenceAssetUrl({ camera_id: cameraId, bundle_id: bundleId }, "snapshot.jpg")
    : frameId && `/api/live/cameras/${cameraId}/scene/frame/${frameId}`;

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    const text = question.trim();
    if (!text || asking || !image) return;
    setAsking(true);
    setError(null);
    try {
      const answer = await liveApi.askScene(cameraId, text, bundleId ? { bundle_id: bundleId } : { frame_id: frameId! });
      setAnswers((prev) => [answer, ...prev]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The question could not be answered.");
    } finally {
      setAsking(false);
    }
  }

  return (
    <Modal title={`Ask about this scene · ${title}`} onClose={onClose}>
      <div className="flex flex-col gap-3 text-[12.5px]">
        <div className="flex aspect-video items-center justify-center overflow-hidden rounded bg-black text-text-tertiary">
          {image ? <img src={image} alt="The picture being asked about" className="h-full w-full object-contain" /> : "Taking the picture…"}
        </div>
        <form onSubmit={(e) => void ask(e)} className="flex gap-2">
          <input
            autoFocus
            value={question}
            maxLength={MAX_QUESTION}
            onChange={(e) => setQuestion(e.target.value)}
            aria-label="Your question"
            placeholder="For example: is anyone carrying a bag?"
            className="min-w-0 flex-1 rounded border border-border-2 bg-bg-3 px-3 py-2 text-text-primary placeholder:text-text-disabled focus:border-accent-blue focus:outline-none"
          />
          <button
            type="submit"
            disabled={asking || !question.trim() || !image}
            className="flex items-center gap-1.5 rounded bg-accent-blue px-3.5 py-2 font-semibold text-on-accent hover:bg-accent-hover disabled:opacity-40"
          >
            {asking ? <LoaderCircle size={13} className="animate-spin" /> : <Send size={13} />} {asking ? "Looking…" : "Ask"}
          </button>
        </form>
        {error && <div role="alert" className="rounded border border-accent-red/35 bg-accent-red/10 px-3 py-2 text-accent-red">{error}</div>}
        {answers.map((a) => (
          <div key={a.event_id} className="rounded border border-border-1 bg-bg-1 px-3 py-2">
            <div className="text-text-tertiary">{a.question}</div>
            <div className="mt-1 text-[13px] text-text-primary">{a.text}</div>
            <div className="mt-1.5 text-[11px] text-accent-amber">{a.label} · {a.seconds.toFixed(1)} s</div>
          </div>
        ))}
      </div>
    </Modal>
  );
}
