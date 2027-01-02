import { useCallback, useEffect, useState } from "react";
import { liveApi, type SceneStatus } from "../api/live";

const POLL_MS = 3000;

/** Whether the on-device scene model is on, and what it is doing. */
export function useSceneStatus() {
  const [status, setStatus] = useState<SceneStatus | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await liveApi.sceneStatus());
    } catch {
      /* keep the last known state; the page works without it */
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return { status, setStatus };
}
