import { TerrainModule } from '../render/terrain/index.ts';
import { devPage } from './harness.ts';
devPage((e) => { e.add(new TerrainModule()); });
