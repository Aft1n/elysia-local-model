import { t } from "elysia"

export const DecisionStateSchema = t.Union([
  t.String(),
  t.Array(t.Unknown()),
  t.Record(t.String(), t.Unknown()),
])

export const DecisionNoulQuestionSchema = t.Object({
  type: t.Literal("noul"),
  instructions: t.String({ minLength: 1 }),
  criteria: t.Optional(
    t.Object({
      true: t.Optional(t.String({ minLength: 1 })),
      false: t.Optional(t.String({ minLength: 1 })),
      yes: t.Optional(t.String({ minLength: 1 })),
      no: t.Optional(t.String({ minLength: 1 })),
    }),
  ),
})

export const DecisionChoiceQuestionSchema = t.Object({
  type: t.Literal("choice"),
  instructions: t.String({ minLength: 1 }),
  criteria: t.Record(t.String(), t.String({ minLength: 1 })),
})

export const DecisionScoreQuestionSchema = t.Object({
  type: t.Literal("score"),
  instructions: t.String({ minLength: 1 }),
  criteria: t.Array(t.String({ minLength: 1 }), { minItems: 2, maxItems: 10 }),
})

export const DecisionQuestionSchema = t.Union([
  DecisionNoulQuestionSchema,
  DecisionChoiceQuestionSchema,
  DecisionScoreQuestionSchema,
])

export const DecisionRequestSchema = t.Object({
  state: DecisionStateSchema,
  questions: t.Record(t.String(), DecisionQuestionSchema),
})

export const DecisionNoulAnswerSchema = t.Object({
  type: t.Literal("noul"),
  noul: t.Number(),
  confidence: t.Optional(t.Number()),
  probabilities: t.Optional(t.Record(t.String(), t.Number())),
})

export const DecisionChoiceAnswerSchema = t.Object({
  type: t.Literal("choice"),
  choice: t.String(),
  probabilities: t.Record(t.String(), t.Number()),
  confidence: t.Optional(t.Number()),
})

export const DecisionScoreAnswerSchema = t.Object({
  type: t.Literal("score"),
  score: t.Number(),
  probabilities: t.Record(t.String(), t.Number()),
  confidence: t.Optional(t.Number()),
  legend: t.Optional(t.Record(t.String(), t.String())),
})

export const DecisionAnswerSchema = t.Union([
  DecisionNoulAnswerSchema,
  DecisionChoiceAnswerSchema,
  DecisionScoreAnswerSchema,
])

export const DecisionUsageSchema = t.Object({
  stateTokens: t.Optional(t.Number()),
  truncated: t.Optional(t.Boolean()),
})

export const DecisionResultSchema = t.Object({
  answers: t.Record(t.String(), DecisionAnswerSchema),
  usage: t.Optional(DecisionUsageSchema),
})

export const LocalModelStatusSchema = t.Object({
  name: t.String(),
  status: t.Union([
    t.Literal("idle"),
    t.Literal("loading"),
    t.Literal("ready"),
    t.Literal("error"),
  ]),
  progress: t.Number(),
  loadedBytes: t.Number(),
  totalBytes: t.Number(),
  file: t.Optional(t.String()),
  device: t.Optional(t.Union([t.Literal("cpu"), t.Literal("wasm"), t.Literal("native")])),
  dtype: t.Optional(t.String()),
  error: t.Optional(t.String()),
})

export const LocalModelPoolStatsSchema = t.Object({
  loaded: t.Number(),
  activeRuns: t.Number(),
  keys: t.Array(t.String()),
})

export const LocalModelHealthSchema = t.Object({
  ok: t.Boolean(),
  runtime: t.Union([t.Literal("node"), t.Literal("bun"), t.Literal("deno")]),
  serverWorker: t.Boolean(),
  pipelines: LocalModelPoolStatsSchema,
  decisions: LocalModelPoolStatsSchema,
  models: t.Record(t.String(), LocalModelStatusSchema),
})
