
export const SIM_PARAMS_WGSL = /* wgsl */ `
struct SimParams {
  dt: f32,
  time: f32,
  gravityEnabled: f32,
  gravity: f32,
  compliance: f32,
  sineAmplitude: f32,
  sineOmega: f32,
  numVerts: u32,
  maxNeighbors: u32,
  drivenIndex: u32,
  _pad0: f32,
  _pad1: f32,
  drivenRestPos: vec4<f32>,
};
`;

export const INTEGRATE_WGSL = SIM_PARAMS_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> predPos: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let pos = positions[i];
  let invMass = pos.w;
  var vel = velocities[i].xyz;

  if (invMass > 0.0 && params.gravityEnabled > 0.5) {
    vel = vel + vec3<f32>(0.0, params.gravity, 0.0) * params.dt;
  }

  var predicted = pos.xyz + vel * params.dt;

  if (i == params.drivenIndex) {
    // Driven vertex is moved directly (kinematically), never via force.
    predicted = params.drivenRestPos.xyz +
      vec3<f32>(0.0, params.sineAmplitude * sin(params.sineOmega * params.time), 0.0);
  } else if (invMass == 0.0) {
    predicted = pos.xyz; // pinned corners never move
  }

  velocities[i] = vec4<f32>(vel, 0.0);
  predPos[i] = vec4<f32>(predicted, invMass);
}
`;

export const SOLVE_WGSL = SIM_PARAMS_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> predIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> predOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> neighbors: array<i32>;
@group(0) @binding(4) var<storage, read> restLengths: array<f32>;

const RELAX: f32 = 0.9;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let pi = predIn[i];
  let invMassI = pi.w;

  if (invMassI == 0.0) {
    predOut[i] = pi; // kinematic vertices (pinned corners + driven vertex) ignore constraints
    return;
  }

  let posI = pi.xyz;
  var correction = vec3<f32>(0.0, 0.0, 0.0);
  var count: f32 = 0.0;
  let base = i * params.maxNeighbors;
  let alphaTilde = params.compliance / (params.dt * params.dt);

  for (var k: u32 = 0u; k < params.maxNeighbors; k = k + 1u) {
    let j = neighbors[base + k];
    if (j < 0) { continue; }
    let pj = predIn[u32(j)];
    let wSum = invMassI + pj.w;
    if (wSum <= 0.0) { continue; }

    let restLen = restLengths[base + k];
    let delta = posI - pj.xyz;
    let dist = length(delta);
    if (dist < 1e-8) { continue; }

    let c = dist - restLen;
    let lambda = c / (wSum + alphaTilde);
    correction = correction - (invMassI * lambda / dist) * delta;
    count = count + 1.0;
  }

  var newPos = posI;
  if (count > 0.0) {
    newPos = posI + (correction / count) * RELAX;
  }

  predOut[i] = vec4<f32>(newPos, invMassI);
}
`;

export const UPDATE_VELOCITY_WGSL = SIM_PARAMS_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> predFinal: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numVerts) { return; }

  let oldPos = positions[i];
  let newPos = predFinal[i];
  let v = (newPos.xyz - oldPos.xyz) / params.dt;

  velocities[i] = vec4<f32>(v, 0.0);
  positions[i] = vec4<f32>(newPos.xyz, oldPos.w);
}
`;


export const RENDER_WGSL = /* wgsl */ `
struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) bary: vec3<f32>,
};

@group(0) @binding(0) var<uniform> viewProj: mat4x4<f32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> triIndices: array<u32>;

@vertex
fn vmain(@builtin(vertex_index) vid: u32) -> VertexOut {
  let corner = vid % 3u;
  let posIndex = triIndices[vid];
  let p = positions[posIndex].xyz;

  var out: VertexOut;
  out.clipPos = viewProj * vec4<f32>(p, 1.0);
  out.worldPos = p;

  if (corner == 0u) {
    out.bary = vec3<f32>(1.0, 0.0, 0.0);
  } else if (corner == 1u) {
    out.bary = vec3<f32>(0.0, 1.0, 0.0);
  } else {
    out.bary = vec3<f32>(0.0, 0.0, 1.0);
  }
  return out;
}

@fragment
fn fmain(in: VertexOut) -> @location(0) vec4<f32> {
  let dx = dpdx(in.worldPos);
  let dy = dpdy(in.worldPos);
  let n = normalize(cross(dx, dy));
  let lightDir = normalize(vec3<f32>(0.4, 0.8, 0.3));
  let diff = max(dot(n, lightDir), 0.0);
  let baseColor = vec3<f32>(0.55, 0.58, 0.62) * (0.35 + 0.65 * diff);

  let d = fwidth(in.bary) * 1.5 + vec3<f32>(1e-6);
  let edgeFactor = min(min(
    smoothstep(vec3<f32>(0.0), d, in.bary).x,
    smoothstep(vec3<f32>(0.0), d, in.bary).y),
    smoothstep(vec3<f32>(0.0), d, in.bary).z);

  let lineColor = vec3<f32>(0.04, 0.04, 0.04);
  let outColor = mix(lineColor, baseColor, edgeFactor);
  return vec4<f32>(outColor, 1.0);
}
`;
