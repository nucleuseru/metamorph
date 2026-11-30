import * as cdk from "aws-cdk-lib";
import * as codebuild from "aws-cdk-lib/aws-codebuild";
import * as iam from "aws-cdk-lib/aws-iam";
import { Construct } from "constructs";

import { config } from "./config";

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
      description: "GitHub Actions runner for metamorph",
      role: serviceRole,
      timeout: cdk.Duration.hours(2),
      environment: {
        buildImage: codebuild.LinuxBuildImage.AMAZON_LINUX_2023_6,
        computeType: codebuild.ComputeType.LARGE,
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
