import { type Atom, useAtomValue } from 'jotai';
import { ChartNoAxesColumn } from 'lucide-react';

export function FPSCounter({ frameTimeAtom }: { frameTimeAtom: Atom<number | null> }) {
  const frameTime = useAtomValue(frameTimeAtom);
  const fps = frameTime === null ? '--' : frameTime > 1000 ? '<1' : Math.round(1000 / frameTime);

  return (
    <div className="flex items-center gap-3 font-mono text-grayscale-80 text-xs opacity-70 dark:text-gray-200">
      <ChartNoAxesColumn size={14} strokeWidth={2.5} className="text-grayscale-60" aria-hidden />
      <div className="flex gap-4">
        <span>FPS: {fps}</span>
        <span>Frame: {frameTime?.toFixed(2) ?? '--'}ms</span>
      </div>
    </div>
  );
}
