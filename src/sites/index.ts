import type { SiteDef, SiteId } from './types.ts';
import { palm } from './palm.ts';
import { alps } from './alps.ts';
import { canyon } from './canyon.ts';
import { everest } from './everest.ts';
import { giza } from './giza.ts';

export type PlayableSiteId = SiteId;

/** Every jump that is defined. */
export const SITES: Record<SiteId, SiteDef> = { palm, alps, canyon, everest, giza };

/** Menu order: the jumps that are switched on. */
export const siteList: readonly SiteDef[] = [palm, alps, canyon, everest, giza];

export const isPlayable = (id: string): id is PlayableSiteId => siteList.some((s) => s.id === id);
