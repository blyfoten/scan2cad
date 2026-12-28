# Libraries of the 3D view

`static/vendor/render3d.js` is a bundle of three.js, three-gpu-pathtracer (the path tracer), three-mesh-bvh and oidn-webgpu
(runs Intel's Open Image Denoise in the browser). `rt_hdr_alb_nrm.tza` holds the denoiser's weights. Both are committed, so the
app needs neither Node nor the internet.

Only to add an import or update a library, with the versions pinned in `package.json`:

```bash
cd scan2cad/cad/web/vendor && npm ci && npm run build
```

three-gpu-pathtracer's WebGPU tracer is new and tied to exact versions of the others. Look at the pictures after an update.
