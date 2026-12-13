# threejs-impostor-trees

**One million trees in the browser, drawn with WebGPU impostors.**

[**Live demo**](https://bkhan23544.github.io/threejs-impostor-trees/) · [License: MIT](LICENSE)

A real-time forest renderer that handles a field of 1,000,000 trees at 60 FPS on an M1 MacBook. Distant trees are not meshes. Each one is a single camera-facing card that shows the right pre-baked view of a real 3D tree, so the GPU draws a few vertices per tree instead of about 20,000 triangles. Trees close to the camera switch to the actual model.

This is the same idea open-world games use for far-away vegetation. Everything here is written from scratch with native WebGPU pipelines and WGSL shaders. Three.js (r186) is only used to load the model and for camera utilities.

> Needs a browser with WebGPU: recent Chrome or Edge on desktop, or Safari with WebGPU enabled.

## Try it

Open the [live demo](https://bkhan23544.github.io/threejs-impostor-trees/), or run it locally:

```bash
git clone https://github.com/bkhan23544/threejs-impostor-trees.git
cd threejs-impostor-trees
python3 -m http.server 8000
# open http://localhost:8000
```

Any static file server works. Opening `index.html` straight from disk will not work, because the page loads ES modules and the model with `fetch`.

For a single self-contained file that opens straight from disk (model, shaders and Three.js modules embedded, about 11 MB), run `python3 tools/build.py` and open the generated `Trees-WebGPU.html`.

## Controls

Drag to orbit, scroll to zoom, press H to hide or show the panel.

| Control | What it does |
| --- | --- |
| Rendering | **Hybrid** (default): GLB trees near the camera, impostors beyond. **Impostor**: impostors only. **GLB reference**: the real mesh of the center tree alone, for comparison. **Base only**: impostors using only the low-resolution views. |
| Impostors from | Hybrid switch distance, 0 to 150 m (default 45 m), enabled only in Hybrid mode. The switch is a hard cut, so it can be visible. |
| Close views | Grid of baked high-resolution directions for large impostors: 12, 23, 45 (default) or 89 per side. |
| Trees | 1, 1,000 (default), 100,000 or 1,000,000 trees. |
| Sun angle | Rotates the light. |
| Tree | Moves the camera close to the center tree. |
| Hills | The default view across the forest. |
| Auto orbit | Starts or pauses a slow orbit. |
| Overview | Looks down from high up, at a distance that grows with the tree count. |

Hills and Overview leave GLB reference mode for Hybrid, and raise a tree count of 1 to 1,000.

## How it works

- **Impostor atlas**: the tree is baked from 144 viewpoints (a 12 × 12 hemi-octahedral grid) into 256² layers. These handle distance, shadows and fallback, and are baked three per frame after loading.
- **View selection**: the vertex shader blends the three baked views around the camera direction. Very small trees (under 95 px) use only the nearest one.
- **Close views**: for impostors larger than 155 px, a cache of eight 1024² layers per attachment is filled on demand, with two or three fresh bakes per frame at most. A virtual grid of 45 × 45 directions (2,025) or 89 × 89 (7,921) decides which directions get sampled. Until a tree's views are ready it falls back to the 12 × 12 set. Fast movement through a dense forest can expose the switch between resolutions.
- **Depth**: cards reproject using stored depth, so they intersect terrain and each other correctly.
- **Root stability**: the trunk pivot comes from a cross section of the woody geometry, and the card follows that axis, so the base of the tree does not slide as you orbit.
- **Instancing and culling**: trees are generated in tiles of up to 1,024. Only tiles inside the view frustum are drawn.
- **Lighting**: baked per-vertex ambient occlusion, self-shadowing on larger impostors, ground shadows, distance fog and a procedural sky.
- **Terrain**: a seeded height grid with 2 m spacing near the clearing, 8 m in the middle and 48 m far away. Root heights use the same triangle interpolation as the ground. Shadow patches follow the grid and fade by 310 m.
- **Memory**: the two mipmapped RGBA8 arrays per tier total about 181 MiB before depth buffers and other resources.

## Measurements

Append `?orbitTest=1` to the URL to render paired mesh and impostor masks of a single tree at 1024 × 768 over 360 one-degree steps and report the error between them. Add `&grid=45` to pick the close-view grid (12, 23, 45 or 89). GPU readback is used only for this diagnostic, and it is not a performance benchmark.

| | Mean error | Peak error |
| --- | --- | --- |
| Ground-clipped baseline | 7.81 px | 14.23 px |
| Anchored root | 0.72 px | 2.09 px |

Canopy mismatch (differing silhouette pixels over the union of both masks, upper 64% of the frame, summed over 360 angles): 11.56% for the original anchored version, 4.16% at 45 × 45 and 3.07% at 89 × 89. This measures silhouette only, not shading or leaf texture. Frame rates depend on the device and camera.

## Known limitations

- Single-layer depth can show gaps at oblique angles.
- The single-view path for very small trees and the hard hybrid threshold can pop.
- Very distant individual trees can alias.
- Orbit camera over rolling terrain only. There is no fly mode.

## Project layout

| File | Purpose |
| --- | --- |
| `index.html` | Entry page, generated by `tools/build.py` from the template and `ao.json` |
| `main.js` | Renderer, impostor baking, terrain, camera and UI logic |
| `trees.wgsl` | WGSL shaders |
| `common.js` | Model loading and shared helpers |
| `realistic_tree.glb` | The tree model |
| `vendor/` | Three.js modules (MIT) |
| `tools/` | Build script (`build.py`), page source (`template.html`) and baked ambient occlusion data (`ao.json`) |

`index.html` loads `main.js`, `common.js`, `trees.wgsl` and the model at run time, so edits to those show up on reload. After editing `tools/template.html` or `tools/ao.json`, run `python3 tools/build.py` (Python 3, no dependencies) and commit the regenerated `index.html`. Run it too whenever you want an up-to-date `Trees-WebGPU.html`. GitHub Pages serves the repo root.

## Contributing

Issues and pull requests are welcome, especially around WebGPU compatibility, popping at the hybrid cutoff, and performance on other GPUs. If you report a rendering problem, include your browser, OS and GPU.

## License

The code is MIT licensed, see [LICENSE](LICENSE). Three.js modules in `vendor/` are copyright the three.js authors, also MIT, see [vendor/LICENSE](vendor/LICENSE).

The tree model, `realistic_tree.glb`, is not covered by the MIT license. It is ["Realistic Tree"](https://sketchfab.com/3d-models/realistic-tree-d989c0f801d847b9a74992ec4ddcfdfc) by [Daniel](https://sketchfab.com/danielpetrov), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
