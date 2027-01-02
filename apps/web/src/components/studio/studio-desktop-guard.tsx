"use client";

import { FilmStripIcon, MaskHappyIcon } from "@phosphor-icons/react";
import Link from "next/link";
import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useIsMobileViewport } from "@/hooks/use-is-mobile-viewport";

/** Routes mobile viewports away from the desktop-only live WebRTC Studio toward Offline Video & Characters. */
export function StudioDesktopGuard({ children }: { readonly children: ReactNode }) {
  const isMobile = useIsMobileViewport();

  if (isMobile) {
    return (
      <div className="mx-auto flex max-w-md flex-col gap-6 py-8">
        <Card size="lg">
          <CardHeader className="gap-2">
            <CardTitle>Live Studio is desktop-only</CardTitle>
            <CardDescription>
              On mobile devices, use the Offline Video Editor to upload videos for character swaps
              and voice cloning, or manage your characters.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <Button render={<Link href="/offline" />} nativeButton={false} className="w-full">
              <FilmStripIcon data-icon="inline-start" />
              Open Offline Video Editor
            </Button>
            <Button
              variant="outline"
              render={<Link href="/characters" />}
              nativeButton={false}
              className="w-full"
            >
              <MaskHappyIcon data-icon="inline-start" />
              Manage Characters
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  return <>{children}</>;
}
