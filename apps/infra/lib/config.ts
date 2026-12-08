export type StageName = "development" | "production";

export const config = {
  region: process.env.CDK_REGION ?? process.env.CDK_DEFAULT_REGION!,
  account: process.env.CDK_ACCOUNT ?? process.env.CDK_DEFAULT_ACCOUNT!,
  databaseName: "metamorph",
  repo: "nucleuseru/metamorph",
  codeConnectionId: process.env.CODE_CONNECTION_ID ?? "a0e6630d-2b8e-428d-83d3-432a00f17d88",
  clientOrigin: {
    production: process.env.PROD_CLIENT_ORIGIN ?? "https://metamorph-edit.vercel.app",
    development: process.env.DEV_CLIENT_ORIGIN ?? "https://metamorph-preview.vercel.app",
  },
  alertEmail: process.env.ALERT_EMAIL ?? "nucleuserumagborie@gmail.com",
} as const;
