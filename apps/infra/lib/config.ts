export type StageName = "development" | "production";

export const config = {
  region: process.env.CDK_DEFAULT_REGION!,
  account: process.env.CDK_DEFAULT_ACCOUNT!,
  databaseName: "metamorph",
  repo: "nucleuseru/metamorph",
  codeConnectionId: "a0e6630d-2b8e-428d-83d3-432a00f17d88",
  clientOrigin: {
    production: "https://metamorph-edit.vercel.app",
    development: "https://metamorph-preview.vercel.app",
  },
  alertEmail: "nucleuserumagborie@gmail.com",
} as const;
