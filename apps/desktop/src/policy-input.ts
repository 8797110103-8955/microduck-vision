import type { PolicyEntry, PreviewInput } from "../generated/types";

export const isWalkingPolicy = (policy: PolicyEntry | undefined) =>
  policy?.slot === "walk" || /walking|velstand/i.test(policy?.file ?? "");

export const inputForPolicy = (policy: PolicyEntry | undefined): PreviewInput => ({
  twist: policy?.command?.defaultTwist ?? (isWalkingPolicy(policy) ? [0.15, 0, 0] : [0, 0, 0]),
  head: [0, 0, 0, 0],
  body: [0, 0, 0],
  targetDistanceM: null,
});
