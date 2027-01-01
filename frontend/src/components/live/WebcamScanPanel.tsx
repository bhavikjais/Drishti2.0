import { useEffect, useState } from "react";
import { Check, Loader2, RefreshCw } from "lucide-react";
import { ApiError } from "../../api/client";
import { liveApi, type Webcam, type WebcamScan } from "../../api/live";

/**
 * Lists the webcams plugged into the server machine, each with a snapshot.
 *
 * A device index means nothing to an operator; the picture is how they tell
 * the laptop's own camera from the USB one. Picking one hands back its camera
 * source: an index, or on a Mac an id that survives the indexes moving.
 */
export function WebcamScanPanel({ selected, onPick }: { selected: string; onPick: (source: string, label: string) => void }) {
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState<WebcamScan | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function scan() {
    setScanning(true);
    setError(null);
    try {
      setResult(await liveApi.webcamScan());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The scan failed.");
    } finally {
      setScanning(false);
    }
  }

  useEffect(() => {
    void scan();
  }, []);

  const webcams: Webcam[] | null = result?.webcams ?? null;
  const steps = result?.permission_steps ?? [];
  const ignored = result?.ignored ?? [];

  return (
    <div className="flex flex-col gap-3 rounded border border-border-1 bg-bg-1 p-3">
      <div className="flex items-center justify-between gap-2">
        <div>
          <div className="text-[12.5px] font-semibold text-text-primary">Webcams on this computer</div>
          <div className="text-[11.5px] text-text-tertiary">Pick one by its picture.</div>
        </div>
        <button
          onClick={() => void scan()}
          disabled={scanning}
          className="inline-flex shrink-0 items-center gap-1.5 rounded border border-border-2 bg-bg-3 px-3 py-1.5 text-[12px] font-semibold text-text-primary hover:bg-bg-4 disabled:opacity-40"
        >
          {scanning ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />}
          {scanning ? "Scanning…" : "Rescan"}
        </button>
      </div>

      {scanning && !webcams && (
        <div className="text-[11.5px] text-text-tertiary">Looking for webcams, this takes a few seconds…</div>
      )}

      {steps.length > 0 && (
        <div className="rounded border border-accent-amber/35 bg-accent-amber/10 px-3 py-2 text-[12px] leading-relaxed text-text-primary">
          <div className="font-semibold">
            {result?.permission === "not_asked"
              ? "macOS is asking to use the camera. Press Allow, then Rescan."
              : "macOS is blocking the camera for Drishti."}
          </div>
          {result?.permission === "not_asked" && <div className="mt-1">If you see no question:</div>}
          <ol className="mt-1 list-decimal pl-4">
            {steps.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        </div>
      )}

      {webcams && webcams.length === 0 && steps.length === 0 && (
        <div className="text-[11.5px] leading-relaxed text-text-tertiary">
          No webcam answered. Check it is plugged in and not open in another app (Zoom, Teams, the Camera app),
          then rescan.
        </div>
      )}

      {webcams && webcams.length > 0 && (
        <div className="grid grid-cols-2 gap-2">
          {webcams.map((w) => {
            const inUse = w.in_use_by !== null;
            const source = w.source ?? String(w.index);
            const label = w.name ?? (w.virtual ? `Phone app ${w.index}` : `Webcam ${w.index}`);
            const picked = selected === source;
            const unusable = inUse || Boolean(w.error);
            return (
              <button
                key={source}
                onClick={() => onPick(source, w.name ?? `WEBCAM-${w.index}`)}
                disabled={unusable}
                className={`relative overflow-hidden rounded border text-left disabled:cursor-not-allowed disabled:opacity-50 ${
                  picked ? "border-accent-blue ring-1 ring-accent-blue" : "border-border-2 hover:border-text-tertiary"
                }`}
              >
                {w.snapshot ? (
                  <img src={w.snapshot} alt={label} className="aspect-[4/3] w-full bg-black object-cover" />
                ) : (
                  <div className="flex aspect-[4/3] w-full items-center justify-center bg-bg-3 px-2 text-center text-[11px] text-text-tertiary">
                    {inUse ? `In use by ${w.in_use_by}` : w.error ?? "No picture"}
                  </div>
                )}
                <div className="flex flex-wrap items-center justify-between gap-x-2 bg-bg-3 px-2 py-1 text-[11px]">
                  <span className="font-semibold text-text-primary">{label}</span>
                  {picked ? (
                    <Check size={12} className="text-accent-blue" />
                  ) : (
                    w.width > 0 && <span className="font-mono text-text-tertiary">{w.width}×{w.height}</span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      )}

      {ignored.length > 0 && (
        <div className="text-[11.5px] text-text-tertiary">Not used: {ignored.join(", ")} (USB webcams only).</div>
      )}

      {error && (
        <div className="rounded border border-accent-red/35 bg-accent-red/10 px-3 py-2 text-[12px] text-accent-red">{error}</div>
      )}
    </div>
  );
}
