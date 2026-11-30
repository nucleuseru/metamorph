import * as cdk from "aws-cdk-lib";
import * as codebuild from "aws-cdk-lib/aws-codebuild";
import * as iam from "aws-cdk-lib/aws-iam";
import { Construct } from "constructs";

import { config } from "./config";

/** Ephemeral AWS CodeBuild runner for GitHub Actions `full` engine Docker builds. */
export class RunnerStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    const [owner, repo] = config.repo.split("/");
    if (!owner || !repo) {
      throw new Error(`Invalid config.repo format: ${config.repo}`);
    }

    const region = this.region;
    const account = this.account;
    const connectionArn = `arn:aws:codeconnections:${region}:${account}:connection/${config.codeConnectionId}`;

    // Inline the CodeConnections policy on the service role so it is attached
    // atomically before CloudFormation creates AWS::CodeBuild::Project.
    const serviceRole = new iam.Role(this, "EngineDockerRunnerRole", {
      assumedBy: new iam.ServicePrincipal("codebuild.amazonaws.com"),
      inlinePolicies: {
        CodeConnectionsAccess: new iam.PolicyDocument({
          statements: [
            new iam.PolicyStatement({
              actions: [
                "codeconnections:GetConnection",
                "codeconnections:GetConnectionToken",
                "codeconnections:UseConnection",
                "codestar-connections:GetConnection",
                "codestar-connections:GetConnectionToken",
                "codestar-connections:UseConnection",
              ],
              resources: [connectionArn],
            }),
          ],
        }),
      },
    });

    const project = new codebuild.Project(this, "EngineDockerRunner", {
      projectName: "metamorph-engine-builder",
      description: "Ephemeral GitHub Actions runner for metamorph-engine full CUDA Docker builds",
      role: serviceRole,
      timeout: cdk.Duration.minutes(60),
      environment: {
        buildImage: codebuild.LinuxBuildImage.STANDARD_7_0,
        // 16 vCPU, 30 GiB RAM, 128 GB disk: headroom for split CUTLASS FP8 CUDA compilation.
        computeType: codebuild.ComputeType.X_LARGE,
        privileged: true,
      },
      source: codebuild.Source.gitHub({
        owner,
        repo,
        webhook: true,
        webhookFilters: [
          codebuild.FilterGroup.inEventOf(codebuild.EventAction.WORKFLOW_JOB_QUEUED),
        ],
      }),
      buildSpec: codebuild.BuildSpec.fromObject({
        version: "0.2",
        phases: {
          build: {
            commands: ["echo 'Managed by GitHub Actions ephemeral runner'"],
          },
        },
      }),
    });

    const cfnProject = project.node.defaultChild as codebuild.CfnProject;
    cfnProject.addPropertyOverride("Source.Auth", {
      Type: "CODECONNECTIONS",
      Resource: connectionArn,
    });

    // oxlint-disable-next-line eslint/no-new
    new cdk.CfnOutput(this, "CodeBuildProjectName", {
      value: project.projectName,
    });
  }
}
