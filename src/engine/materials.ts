export interface VoxelMaterialMeta {
  id: number;
  name: string;
  swatch: string;
  absorptionLabel: string;
  buildable: boolean;
}

export const VOXEL_MATERIALS: VoxelMaterialMeta[] = [
  { id: 3, name: 'Limestone', swatch: '#C7BA9F', absorptionLabel: 'Reflective · 7%', buildable: true },
  { id: 5, name: 'Terracotta', swatch: '#C25C3B', absorptionLabel: 'Warm · 14%', buildable: true },
  { id: 4, name: 'Slate', swatch: '#5C6673', absorptionLabel: 'Bright · 6%', buildable: true },
  { id: 6, name: 'Oak Timber', swatch: '#704A2B', absorptionLabel: 'Damped · 26%', buildable: true },
  { id: 7, name: 'Plaster', swatch: '#E3D9C2', absorptionLabel: 'Crisp · 12%', buildable: true },
  { id: 12, name: 'Amber Lantern', swatch: '#FFBD42', absorptionLabel: 'Emissive · 18%', buildable: true },
  { id: 13, name: 'Copper', swatch: '#458F80', absorptionLabel: 'Bright · 4%', buildable: true },
  { id: 8, name: 'Foliage', swatch: '#407D33', absorptionLabel: 'Absorptive · 76%', buildable: true },
];

export type ToolId = 'chisel' | 'blaster' | 'build' | 'boulder' | 'ping';

export interface ToolMeta {
  id: ToolId;
  key: string;
  name: string;
  role: string;
}

export const TOOLS: ToolMeta[] = [
  { id: 'chisel', key: '1', name: 'Chisel', role: 'Carve single voxel' },
  { id: 'blaster', key: '2', name: 'Blaster', role: 'Crater + collapse' },
  { id: 'build', key: '3', name: 'Build', role: 'Place material' },
  { id: 'boulder', key: '4', name: 'Boulder', role: 'Physics wrecking ball' },
  { id: 'ping', key: '5', name: 'Acoustic', role: 'Place sound beacon' },
];
