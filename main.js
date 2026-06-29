import { identity, multiply, perspective, lookAt } from './mat4.js';
import { INTEGRATE_WGSL, SOLVE_WGSL, UPDATE_VELOCITY_WGSL, RENDER_WGSL } from './shaders.js';

const GRID_N = 11;            
const SPACING = 0.2;          
const MAX_NEIGHBORS = 6;     
const SUBSTEPS = 8;           
const ITERATIONS = 3;        
const GRAVITY = -9.8;
const COMPLIANCE = 0.00005;   
const SINE_AMPLITUDE = 0.15;
const SINE_OMEGA = 2 * Math.PI * 0.5; // ~0.5 Hz
const MAX_DT = 1 / 30;        

function buildMesh() {
  const numVerts = GRID_N * GRID_N;
  const positions = new Float32Array(numVerts * 4); 

  const index = (col, row) => row * GRID_N + col;

  for (let row = 0; row < GRID_N; row++) {
    for (let col = 0; col < GRID_N; col++) {
      const i = index(col, row);
      const x = (col - (GRID_N - 1) / 2) * SPACING;
      const z = (row - (GRID_N - 1) / 2) * SPACING;
      positions[i * 4 + 0] = x;
      positions[i * 4 + 1] = 0;
      positions[i * 4 + 2] = z;
      positions[i * 4 + 3] = 1; 
    }
  }

  const cornerIndices = [
    index(0, 0),
    index(GRID_N - 1, 0),
    index(0, GRID_N - 1),
    index(GRID_N - 1, GRID_N - 1),
  ];
  for (const ci of cornerIndices) positions[ci * 4 + 3] = 0;

  const center = (GRID_N - 1) / 2;
  const drivenIndex = index(center, center);
  positions[drivenIndex * 4 + 3] = 0; 

  const numCells = (GRID_N - 1) * (GRID_N - 1);
  const triIndices = new Uint32Array(numCells * 2 * 3);
  let t = 0;
  for (let row = 0; row < GRID_N - 1; row++) {
    for (let col = 0; col < GRID_N - 1; col++) {
      const a = index(col, row);
      const b = index(col + 1, row);
      const c = index(col, row + 1);
      const d = index(col + 1, row + 1);
      triIndices[t++] = a; triIndices[t++] = b; triIndices[t++] = d;
      triIndices[t++] = a; triIndices[t++] = d; triIndices[t++] = c;
    }
  }

  const adjacency = Array.from({ length: numVerts }, () => new Set());
  const addEdge = (u, v) => { adjacency[u].add(v); adjacency[v].add(u); };
  for (let k = 0; k < triIndices.length; k += 3) {
    const i0 = triIndices[k], i1 = triIndices[k + 1], i2 = triIndices[k + 2];
    addEdge(i0, i1); addEdge(i1, i2); addEdge(i2, i0);
  }

  const neighbors = new Int32Array(numVerts * MAX_NEIGHBORS).fill(-1);
  const restLengths = new Float32Array(numVerts * MAX_NEIGHBORS);
  for (let i = 0; i < numVerts; i++) {
    const base = i * MAX_NEIGHBORS;
    const list = [...adjacency[i]];
    if (list.length > MAX_NEIGHBORS) {
      throw new Error(`Vertex ${i} has ${list.length} neighbors > MAX_NEIGHBORS`);
    }
    const xi = positions[i * 4 + 0], yi = positions[i * 4 + 1], zi = positions[i * 4 + 2];
    list.forEach((j, k) => {
      neighbors[base + k] = j;
      const dx = xi - positions[j * 4 + 0];
      const dy = yi - positions[j * 4 + 1];
      const dz = zi - positions[j * 4 + 2];
      restLengths[base + k] = Math.hypot(dx, dy, dz);
    });
  }

  return { numVerts, positions, triIndices, neighbors, restLengths, drivenIndex };
}

async function init() {
  const canvas = document.getElementById('gpuCanvas');
  const errorBox = document.getElementById('errorBox');

  if (!navigator.gpu) {
    errorBox.classList.remove('hidden');
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    errorBox.classList.remove('hidden');
    return;
  }
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', (e) => {
    console.error('WebGPU error:', e.error.message);
    errorBox.textContent = 'WebGPU error: ' + e.error.message;
    errorBox.classList.remove('hidden');
  });

  const context = canvas.getContext('webgpu');
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: canvasFormat, alphaMode: 'opaque' });

  const mesh = buildMesh();
  const numVerts = mesh.numVerts;
  const numTriVerts = mesh.triIndices.length; 

  const positionsBuffer = device.createBuffer({
    size: mesh.positions.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(positionsBuffer, 0, mesh.positions);

  const velocitiesBuffer = device.createBuffer({
    size: numVerts * 4 * 4, 
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const predPosA = device.createBuffer({
    size: numVerts * 4 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const predPosB = device.createBuffer({
    size: numVerts * 4 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const neighborsBuffer = device.createBuffer({
    size: mesh.neighbors.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(neighborsBuffer, 0, mesh.neighbors);

  const restLengthsBuffer = device.createBuffer({
    size: mesh.restLengths.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(restLengthsBuffer, 0, mesh.restLengths);

  const triIndicesBuffer = device.createBuffer({
    size: mesh.triIndices.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(triIndicesBuffer, 0, mesh.triIndices);

  const simParamsBuffer = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const simParamsArrayBuffer = new ArrayBuffer(64);
  const simF32 = new Float32Array(simParamsArrayBuffer);
  const simU32 = new Uint32Array(simParamsArrayBuffer);

  const drivenRestX = mesh.positions[mesh.drivenIndex * 4 + 0];
  const drivenRestY = mesh.positions[mesh.drivenIndex * 4 + 1];
  const drivenRestZ = mesh.positions[mesh.drivenIndex * 4 + 2];

  function writeSimParams(dt, time, gravityEnabled) {
    simF32[0] = dt;
    simF32[1] = time;
    simF32[2] = gravityEnabled ? 1 : 0;
    simF32[3] = GRAVITY;
    simF32[4] = COMPLIANCE;
    simF32[5] = SINE_AMPLITUDE;
    simF32[6] = SINE_OMEGA;
    simU32[7] = numVerts;
    simU32[8] = MAX_NEIGHBORS;
    simU32[9] = mesh.drivenIndex;
    simF32[10] = 0;
    simF32[11] = 0;
    simF32[12] = drivenRestX;
    simF32[13] = drivenRestY;
    simF32[14] = drivenRestZ;
    simF32[15] = 0;
    device.queue.writeBuffer(simParamsBuffer, 0, simParamsArrayBuffer);
  }

  const renderUniformBuffer = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const integrateModule = device.createShaderModule({ code: INTEGRATE_WGSL });
  const solveModule = device.createShaderModule({ code: SOLVE_WGSL });
  const updateVelModule = device.createShaderModule({ code: UPDATE_VELOCITY_WGSL });

  const integratePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: integrateModule, entryPoint: 'main' },
  });
  const solvePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: solveModule, entryPoint: 'main' },
  });
  const updateVelPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: updateVelModule, entryPoint: 'main' },
  });

  const integrateBindGroup = device.createBindGroup({
    layout: integratePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: simParamsBuffer } },
      { binding: 1, resource: { buffer: positionsBuffer } },
      { binding: 2, resource: { buffer: velocitiesBuffer } },
      { binding: 3, resource: { buffer: predPosA } },
    ],
  });

  const makeSolveBindGroup = (predIn, predOut) => device.createBindGroup({
    layout: solvePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: simParamsBuffer } },
      { binding: 1, resource: { buffer: predIn } },
      { binding: 2, resource: { buffer: predOut } },
      { binding: 3, resource: { buffer: neighborsBuffer } },
      { binding: 4, resource: { buffer: restLengthsBuffer } },
    ],
  });
  const solveAtoB = makeSolveBindGroup(predPosA, predPosB);
  const solveBtoA = makeSolveBindGroup(predPosB, predPosA);

  const makeUpdateVelBindGroup = (predFinal) => device.createBindGroup({
    layout: updateVelPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: simParamsBuffer } },
      { binding: 1, resource: { buffer: positionsBuffer } },
      { binding: 2, resource: { buffer: velocitiesBuffer } },
      { binding: 3, resource: { buffer: predFinal } },
    ],
  });
  const updateVelFinalA = makeUpdateVelBindGroup(predPosA);
  const updateVelFinalB = makeUpdateVelBindGroup(predPosB);

 
  const finalIsA = ITERATIONS % 2 === 0;
  const updateVelBindGroup = finalIsA ? updateVelFinalA : updateVelFinalB;

  const workgroups = Math.ceil(numVerts / 64);

  const renderModule = device.createShaderModule({ code: RENDER_WGSL });
  const renderPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: renderModule, entryPoint: 'vmain' },
    fragment: { module: renderModule, entryPoint: 'fmain', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const renderBindGroup = device.createBindGroup({
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: renderUniformBuffer } },
      { binding: 1, resource: { buffer: positionsBuffer } },
      { binding: 2, resource: { buffer: triIndicesBuffer } },
    ],
  });

  let depthTexture = null;
  let viewProj = identity();

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width === width && canvas.height === height && depthTexture) return;

    canvas.width = width;
    canvas.height = height;

    if (depthTexture) depthTexture.destroy();
    depthTexture = device.createTexture({
      size: [width, height],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const aspect = width / height;
    const proj = perspective((45 * Math.PI) / 180, aspect, 0.1, 20);
    const view = lookAt([0, 2.4, 2.8], [0, -0.15, 0], [0, 1, 0]);
    viewProj = multiply(proj, view);
    device.queue.writeBuffer(renderUniformBuffer, 0, viewProj);
  }
  resize();
  window.addEventListener('resize', resize);

  let gravityEnabled = false;
  const gravityCheckbox = document.getElementById('gravityCheckbox');
  gravityCheckbox.addEventListener('change', () => {
    gravityEnabled = gravityCheckbox.checked;
  });

  let simTime = 0;
  let lastTimestamp = null;

  function frame(timestamp) {
    if (lastTimestamp === null) lastTimestamp = timestamp;
    let dt = (timestamp - lastTimestamp) / 1000;
    lastTimestamp = timestamp;
    dt = Math.min(dt, MAX_DT);

    resize();

    const dtSub = dt / SUBSTEPS;
    for (let s = 0; s < SUBSTEPS && dt > 0; s++) {
      simTime += dtSub;
      writeSimParams(dtSub, simTime, gravityEnabled);

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();

      pass.setPipeline(integratePipeline);
      pass.setBindGroup(0, integrateBindGroup);
      pass.dispatchWorkgroups(workgroups);

      pass.setPipeline(solvePipeline);
      for (let it = 0; it < ITERATIONS; it++) {
        pass.setBindGroup(0, it % 2 === 0 ? solveAtoB : solveBtoA);
        pass.dispatchWorkgroups(workgroups);
      }

      pass.setPipeline(updateVelPipeline);
      pass.setBindGroup(0, updateVelBindGroup);
      pass.dispatchWorkgroups(workgroups);

      pass.end();
      device.queue.submit([encoder.finish()]);
    }

    const renderEncoder = device.createCommandEncoder();
    const renderPass = renderEncoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.13, g: 0.14, b: 0.15, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    renderPass.setPipeline(renderPipeline);
    renderPass.setBindGroup(0, renderBindGroup);
    renderPass.draw(numTriVerts);
    renderPass.end();
    device.queue.submit([renderEncoder.finish()]);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

init().catch((err) => {
  console.error(err);
  const errorBox = document.getElementById('errorBox');
  errorBox.textContent = 'JS error: ' + err.message + '\n' + (err.stack || '');
  errorBox.classList.remove('hidden');
});
