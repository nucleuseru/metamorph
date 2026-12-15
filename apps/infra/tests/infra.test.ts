import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import * as cdk from "aws-cdk-lib";
import { Match, Template } from "aws-cdk-lib/assertions";

import { AppStage } from "../lib/app-stage";
import { PipelineStack } from "../lib/pipeline-stack";
import { RunnerStack } from "../lib/runner-stack";

const env = { account: "123456789012", region: "eu-north-1" };

function assertNoAction(
  stages: ReadonlyArray<{
    readonly Actions?: ReadonlyArray<{ readonly Name?: string }>;
  }>,
  actionName: string,
): void {
  const names = stages.flatMap((s) => (s.Actions ?? []).map((a) => a.Name));
  expect(names).not.toContain(actionName);
}

describe("Metamorph Infra", () => {
  test("Pipeline-Development and Pipeline-Production synthesize with expected approval gates", () => {
    const app = new cdk.App();

    const devPipeline = new PipelineStack(app, "Pipeline-Development", {
      env,
      branchName: "development",
      environmentName: "development",
    });

    const prodPipeline = new PipelineStack(app, "Pipeline-Production", {
      env,
      branchName: "main",
      environmentName: "production",
    });

    const devTemplate = Template.fromStack(devPipeline);
    devTemplate.hasResourceProperties("AWS::CodePipeline::Pipeline", {
      Name: "Pipeline-development",
      Stages: Match.arrayWith([
        Match.objectLike({ Name: "Source" }),
        Match.objectLike({ Name: "development" }),
      ]),
    });
    const devPipelines = Object.values(devTemplate.findResources("AWS::CodePipeline::Pipeline"));
    const devStages = (devPipelines[0]?.Properties?.["Stages"] ?? []) as ReadonlyArray<{
      readonly Name?: string;
      readonly Actions?: ReadonlyArray<{ readonly Name?: string }>;
    }>;
    assertNoAction(devStages, "PromoteToProduction");

    const prodTemplate = Template.fromStack(prodPipeline);
    prodTemplate.hasResourceProperties("AWS::CodePipeline::Pipeline", {
      Name: "Pipeline-production",
      Stages: Match.arrayWith([
        Match.objectLike({
          Name: "production",
          Actions: Match.arrayWith([Match.objectLike({ Name: "PromoteToProduction" })]),
        }),
      ]),
    });
  });

  test("AppStage provisions cost-effective network, storage, database, and HTTPS compute", () => {
    const app = new cdk.App();
    const stage = new AppStage(app, "development", {
      env,
      stageName: "development",
    });

    const networkStack = stage.node.findChild("NetworkStack") as cdk.Stack;
    const networkTemplate = Template.fromStack(networkStack);
    networkTemplate.resourceCountIs("AWS::EC2::NatGateway", 0);
    networkTemplate.hasResourceProperties("AWS::EC2::VPCEndpoint", {
      VpcEndpointType: "Gateway",
    });

    const storageStack = stage.node.findChild("StorageStack") as cdk.Stack;
    const storageTemplate = Template.fromStack(storageStack);
    storageTemplate.hasResourceProperties("AWS::S3::Bucket", {
      PublicAccessBlockConfiguration: {
        BlockPublicAcls: true,
        BlockPublicPolicy: true,
        IgnorePublicAcls: true,
        RestrictPublicBuckets: true,
      },
    });

    const dbStack = stage.node.findChild("DatabaseStack") as cdk.Stack;
    const dbTemplate = Template.fromStack(dbStack);
    dbTemplate.hasResourceProperties("AWS::RDS::DBInstance", {
      DBInstanceClass: "db.t4g.micro",
      StorageEncrypted: true,
      DeletionProtection: false,
      DBName: "metamorph",
    });

    const computeStack = stage.node.findChild("ComputeStack") as cdk.Stack;
    const computeTemplate = Template.fromStack(computeStack);
    computeTemplate.hasResourceProperties("AWS::EC2::Instance", {
      InstanceType: "t4g.small",
      MetadataOptions: Match.objectLike({
        HttpTokens: "required",
      }),
    });
    computeTemplate.hasResourceProperties("AWS::CloudFront::Distribution", {
      DistributionConfig: Match.objectLike({
        PriceClass: "PriceClass_100",
        DefaultCacheBehavior: Match.objectLike({
          ViewerProtocolPolicy: "redirect-to-https",
        }),
      }),
    });
    computeTemplate.hasResourceProperties("AWS::EC2::SecurityGroup", {
      SecurityGroupIngress: Match.arrayWith([
        Match.objectLike({ IpProtocol: "udp", FromPort: 3478, ToPort: 3478 }),
        Match.objectLike({ IpProtocol: "tcp", FromPort: 3478, ToPort: 3478 }),
        Match.objectLike({ IpProtocol: "udp", FromPort: 49152, ToPort: 50152 }),
      ]),
    });
    computeTemplate.hasOutput("CoturnUrl", {});
  });

  test("Production stage enables RDS deletion protection and alarms", () => {
    const app = new cdk.App();
    const stage = new AppStage(app, "production", {
      env,
      stageName: "production",
    });

    const dbStack = stage.node.findChild("DatabaseStack") as cdk.Stack;
    const dbTemplate = Template.fromStack(dbStack);
    dbTemplate.hasResourceProperties("AWS::RDS::DBInstance", {
      DeletionProtection: true,
      BackupRetentionPeriod: 14,
    });
    dbTemplate.hasResourceProperties("AWS::CloudWatch::Alarm", {
      MetricName: "FreeStorageSpace",
    });

    const computeStack = stage.node.findChild("ComputeStack") as cdk.Stack;
    const computeTemplate = Template.fromStack(computeStack);
    computeTemplate.hasResourceProperties("AWS::CloudWatch::Alarm", {
      MetricName: "StatusCheckFailed_System",
    });
    computeTemplate.hasResourceProperties("AWS::CloudWatch::Alarm", {
      MetricName: "CPUCreditBalance",
    });
  });

  test("ApiImage Docker asset includes API workspaces and excludes vendor and web", () => {
    const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "metamorph-cdk-asset-test-"));
    try {
      const app = new cdk.App({ outdir: outDir });
      const stage = new AppStage(app, "development", {
        env,
        stageName: "development",
      });
      const assembly = app.synth();
      const stageArtifact = assembly.getNestedAssembly(stage.artifactId);
      const computeStack = stage.node.findChild("ComputeStack") as cdk.Stack;
      const assetFile = path.join(
        stageArtifact.directory,
        `${computeStack.artifactId}.assets.json`,
      );
      expect(fs.existsSync(assetFile)).toBe(true);
      const assetsJson = JSON.parse(fs.readFileSync(assetFile, "utf8")) as {
        dockerImages: Record<string, { source: { directory: string; dockerFile: string } }>;
      };
      const apiImageEntry = Object.values(assetsJson.dockerImages)[0];
      expect(apiImageEntry).toBeDefined();

      const stagedDir = path.resolve(stageArtifact.directory, apiImageEntry!.source.directory);
      expect(fs.existsSync(path.join(stagedDir, "apps/api/Dockerfile"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "apps/api/package.json"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "package.json"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "pnpm-lock.yaml"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "tsconfig.base.json"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "packages/shared-ts/package.json"))).toBe(true);
      expect(fs.existsSync(path.join(stagedDir, "vendor"))).toBe(false);
      expect(fs.existsSync(path.join(stagedDir, "apps/web"))).toBe(false);
    } finally {
      fs.rmSync(outDir, { recursive: true, force: true });
    }
  });

  test("EngineRunnerStack provisions CodeBuild GitHub Actions runner with balanced compute", () => {
    const app = new cdk.App();
    const runnerStack = new RunnerStack(app, "EngineRunnerStack", { env });
    const template = Template.fromStack(runnerStack);

    template.hasResourceProperties("AWS::CodeBuild::Project", {
      Name: "metamorph-engine-builder",
      Environment: Match.objectLike({
        ComputeType: "BUILD_GENERAL1_LARGE",
        PrivilegedMode: true,
      }),
      Source: Match.objectLike({
        Type: "GITHUB",
        Auth: {
          Type: "CODECONNECTIONS",
          Resource: Match.stringLikeRegexp(
            "arn:aws:codeconnections:eu-north-1:123456789012:connection/",
          ),
        },
      }),
      Triggers: {
        Webhook: true,
        FilterGroups: [
          [
            Match.objectLike({
              Type: "EVENT",
              Pattern: "WORKFLOW_JOB_QUEUED",
            }),
          ],
        ],
      },
    });
  });
});
