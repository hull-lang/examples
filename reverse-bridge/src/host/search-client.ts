import type { Command, Result, Round, Search } from "./search";

// A single outstanding round bounds queue depth. Only a reset sends the
// whole slab. Each reply transfers ownership of a certified Brain snapshot.
export async function connectWorker(fail: (reason: string) => void): Promise<Search | undefined> {
  if (typeof Worker === "undefined") return;
  let worker: Worker;
  try {
    worker = new Worker(new URL("./search.worker.ts", import.meta.url), { type: "module" });
  } catch (error) {
    console.warn("Search worker unavailable", error);
    return;
  }
  let closed = false;
  let pending: ((result?: Round) => void) | undefined;
  const send = (command: Command, transfer: Transferable[] = []) => worker.postMessage(command, transfer);
  function dispose() {
    if (closed) return;
    closed = true;
    pending?.();
    pending = undefined;
    send({ kind: "dispose" });
  }
  return new Promise((resolve, reject) => {
    let ready = false;
    function error(reason: string) {
      if (closed) {
        console.error(reason);
        return;
      }
      closed = true;
      pending?.();
      pending = undefined;
      if (ready) fail(reason);
      else reject(Error(reason));
    }
    worker.onerror = event => {
      error(event.message || "Search worker crashed");
      worker.terminate();
    };
    worker.onmessageerror = () => {
      error("Failed to receive the search result");
      worker.terminate();
    };
    worker.onmessage = ({ data }: MessageEvent<Result>) => {
      switch (data.kind) {
        case "unavailable":
          console.warn("Using local bridge search.", data.reason);
          worker.terminate();
          resolve(undefined);
          break;
        case "error":
          error(data.reason);
          break;
        case "closed":
          worker.terminate();
          break;
        case "ready":
          ready = true;
          resolve({
            backend: "worker", tuning: data.tuning, width: data.width,
            evaluate(input) {
              if (pending || closed) throw Error("Invalid search request");
              return new Promise<Round | undefined>((accept) => {
                pending = accept;
                send({ kind: "evaluate", input }, input ? [input.buffer] : []);
              });
            },
            cancel() { if (!closed && pending) send({ kind: "cancel" }); },
            dispose,
          });
          break;
        case "round":
          pending?.(data.result);
          pending = undefined;
          break;
      }
    };
  });
}
