/** Shared Recharts styling: recessive grid and axes, text in text colours (never series colours). */
export const AXIS_PROPS = {
  stroke: "var(--chart-axis)",
  tick: { fill: "var(--chart-text)", fontSize: 11 },
  tickLine: false,
} as const;

export const GRID_PROPS = { stroke: "var(--chart-grid)", strokeDasharray: undefined, vertical: false } as const;
