import type * as commands from "../../generated/types";

export function taskConfiguration(
  taskId: string,
): Awaited<ReturnType<typeof commands.trainingTaskConfiguration>> {
  const appTask = taskId.startsWith("Microduck-");
  const numEnvs = appTask ? 6912 : 64;
  const iterations = 100;
  return {
    taskId,
    runner: "fixture.Runner",
    algorithm: "PPO",
    maxIterations: iterations,
    training: {
      numEnvs,
      controlHz: 50,
      episodeLengthS: 20,
      terrain: "plane",
      json: '{"mode":"training"}',
    },
    play: {
      numEnvs: 1,
      controlHz: 50,
      episodeLengthS: 40,
      terrain: "plane",
      json: '{"mode":"play"}',
    },
    rlJson: '{"algorithm":"PPO"}',
    parameters: [
      {
        key: "num_envs",
        flag: "--num-envs",
        defaultValue: numEnvs,
        defaultSource: "application",
        minimum: 1,
        maximum: 4294967295,
      },
      {
        key: "iterations",
        flag: "--iterations",
        defaultValue: iterations,
        defaultSource: "task",
        minimum: 1,
        maximum: 4294967295,
      },
      {
        key: "seed",
        flag: "--seed",
        defaultValue: 0,
        defaultSource: "task",
        minimum: 0,
        maximum: 2147483647,
      },
    ].map((field) => ({ ...field, kind: "integer", choices: [], help: null })),
  };
}
