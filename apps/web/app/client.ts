export type Row = Record<string, any>;
export type Space = {
  projects: Row[];
  models: Row[];
  builds: Row[];
  deployments: Row[];
  jobs: Row[];
};
export const root = "/lkm/v1";
export async function api(
  path: string,
  method = "GET",
  body?: unknown,
  headers: Record<string, string> = {},
) {
  const multipart = body instanceof FormData;
  const res = await fetch(path, {
    method,
    credentials: "same-origin",
    headers: {
      ...(!multipart && body !== undefined
        ? { "Content-Type": "application/json" }
        : {}),
      "X-CSRF-Token": sessionStorage.getItem("lf-csrf") || "",
      ...headers,
    },
    body:
      body === undefined ? undefined : multipart ? body : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : data.error?.message || "Request failed (" + res.status + ")",
    );
  return { data, headers: res.headers };
}
export async function json(
  path: string,
  method = "GET",
  body?: unknown,
  headers: Record<string, string> = {},
) {
  return (await api(path, method, body, headers)).data;
}
export async function waitJob(id: string) {
  for (let i = 0; i < 1300; i++) {
    const j = await json(root + "/jobs/" + id);
    if (j.status === "succeeded") return j;
    if (["failed", "canceled"].includes(j.status))
      throw Error(j.error || j.status);
    await new Promise((r) => setTimeout(r, 500));
  }
  throw Error("Job is still running. Open Operations for progress.");
}
