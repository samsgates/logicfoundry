import type { components } from "./api.generated";
import { api, root } from "./client";
export type EvaluationInput = components["schemas"]["Evaluate"];
export type RetrievalInput = components["schemas"]["Retrieve"];
export async function evaluateModel(input: EvaluationInput) {
  return (await api(root + "/evaluate", "POST", input)).data;
}
export async function retrieveEvidence(input: RetrievalInput) {
  return (await api(root + "/retrieve", "POST", input)).data;
}
