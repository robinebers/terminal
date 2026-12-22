// Free camera over a complete site: terrain, city, plants, clouds (no aircraft or people). For look development.
import { CityModule } from '../render/city/index.ts';
import { CloudModule } from '../render/clouds/index.ts';
import { FallsModule } from '../render/falls/index.ts';
import { LifeModule } from '../render/life/index.ts';
import { TerrainModule } from '../render/terrain/index.ts';
import { VegetationModule } from '../render/vegetation/index.ts';
import { devPage } from './harness.ts';
devPage((e, q) => { e.add(new TerrainModule()); e.add(new CityModule()); e.add(new VegetationModule()); e.add(new FallsModule()); e.add(new LifeModule()); if (!q.get('noclouds')) e.add(new CloudModule()); });
