![Atelier 3D — Open-Source 3D Garment Studio](docs/atelier3d-header.png)

# Atelier 3D

A lightweight, free, open-source **3D garment design & cloth simulation studio** running 100% in the browser on **WebGPU** — powered by a minimal WebGPU port of the [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo).

Live app (GitHub Pages): **https://atelierforall.github.io/Atelier3d/** *(requires WebGPU: Chrome 113+, Edge, or Safari 18+)*

## Features (v0.1)

- **2D Sewing Pattern Drafting**: Interactive cm-scale drafting table with cubic Bézier curves, live edge lengths, pan/zoom, Draw (`P`) & Seam (`S`) tools, Mirror, and 1:1 cm **SVG Import / Export** (with dashed seam allowances).
- **Starter Garments**: Built-in **Bodice + A-Line Dress** and **Classic Top** patterns ready to sew and drape live.
- **Fabric Library**: 8 physically calibrated fashion fabrics (Silk Charmeuse, Cotton Poplin, Belgian Linen, Raw Indigo Denim, Cotton Jersey, Silk Organza, Wool Crepe, Scuba Neoprene) with live Weight, Stretch, Bending Stiffness, Friction, and Color controls.
- **Real-Time WebGPU NeDO Cloth Solver**: 8× register-blocked WGSL compute port of `LearnedOptimizer(width=96, depth=1)` (~113k params, 452 KB) with zero-atomic elasticity/stitch gradients and smooth studio normals.
- **Fit & Construction**: Full-body parametric Female & Male avatars with live **Bust / Waist / Hips / Height (cm)** sliders, **Fit / Tension Heatmap** overlay, and **3D Grab & Pin** (`Grab 3D` / `Alt+Drag` / `Shift+Click`).
- **Save, Load & Lookbook Export**: `.atelier.json` project save/load, automatic browser autosave, turntable spin, and 1-click studio **PNG** snapshot.

## Local Development

```bash
npm install
npm run dev
```

Run tests and production build:

```bash
npm test
npm run build
```

## Acknowledgements & License

- Pretrained neural optimizer weights (`public/weights.bin`) and analytical cloth energy formulation are adapted from [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (Apache License 2.0).
- Realistic female & male full-body avatar meshes (`public/avatars/*.bin`, `*.sdf`) are baked from the [MakeHuman / MPFB2](https://github.com/makehumancommunity/mpfb2) base mesh and macrodetail targets (CC0 1.0 Public Domain).
- Licensed under the [Apache License 2.0](LICENSE).
