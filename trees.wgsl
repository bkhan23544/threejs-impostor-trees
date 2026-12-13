struct Globals {
  vp: mat4x4f,
  eye: vec4f, // w = projection scale in pixels
  light: vec4f, // w = tree radius
  param: vec4f, // mode, center height, base ready, fallback view
  root: vec4f,
  settings: vec4f,
  inverseVP: mat4x4f,
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var linearS: sampler;
@group(0) @binding(2) var diffuse: texture_2d<f32>;
@group(0) @binding(3) var normalTex: texture_2d<f32>;
struct CaptureParams { view:vec4f, projection:vec4f }
@group(0) @binding(4) var<uniform> capture: CaptureParams;
@group(0) @binding(5) var lowC: texture_2d_array<f32>;
@group(0) @binding(6) var lowN: texture_2d_array<f32>;
@group(0) @binding(7) var highC: texture_2d_array<f32>;
@group(0) @binding(8) var highN: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read> slots: array<i32>;
@group(0) @binding(10) var<storage, read> forest: array<vec4f>;

@group(0) @binding(11) var<storage, read> altitude: array<f32>;
@group(0) @binding(12) var<storage, read> land: array<vec4f>;
@group(0) @binding(13) var<storage, read> shadowList: array<u32>;
@group(0) @binding(14) var<storage, read> meshList: array<u32>;
fn basis(d:vec3f) -> mat3x3f {
  let refUp = select(vec3f(0,1,0),vec3f(0,0,-1),abs(d.y)>0.999);
  let r = normalize(cross(refUp,d));
  return mat3x3f(r,cross(d,r),d);
}
fn rotate(v:vec3f,a:f32) -> vec3f {
  return vec3f(v.x*cos(a)+v.z*sin(a),v.y,v.z*cos(a)-v.x*sin(a));
}
fn center(t:vec4f,i:u32) -> vec3f { return vec3f(t.x,altitude[i]+g.param.y*t.w,t.y); }
struct Vertex {
  @location(0) p:vec3f, @location(1) n:vec3f, @location(2) tangent:vec4f,
  @location(3) uv:vec2f, @location(4) aux:vec2f,
}
struct Surface {
  @builtin(position) pos:vec4f, @location(0) n:vec3f, @location(1) tangent:vec4f,
  @location(2) uv:vec2f, @location(3) aux:vec2f,
}
@vertex fn bake(v:Vertex) -> Surface {
  let p = v.p*basis(capture.view.xyz)/capture.view.w;
  let inv=capture.projection.x;
  let extent=sqrt(1.0-inv*inv);
  // Orthographic for the base grid. Perspective for nearby tree captures.
  let clip=vec4f(p.xy*extent,0.5*(1.0-p.z)*(1.0-inv),1.0-inv*p.z);
  return Surface(clip,v.n,v.tangent,v.uv,v.aux);
}
@vertex fn mesh(v:Vertex,@builtin(instance_index) i:u32) -> Surface {
  let idx=meshList[i];
  let t = forest[idx];
  let p = center(t,idx)+rotate(v.p,t.z)*t.w;
  return Surface(g.vp*vec4f(p,1),rotate(v.n,t.z),vec4f(rotate(v.tangent.xyz,t.z),v.tangent.w),v.uv,v.aux);
}
struct Pair { @location(0) color:vec4f, @location(1) data:vec4f }
fn material(v:Surface,front:bool) -> Pair {
  let c = textureSample(diffuse,linearS,v.uv);
  let m = textureSample(normalTex,linearS,v.uv).xyz*2.0-1.0;
  if(v.aux.y>0.5 && c.a<0.4){discard;}
  let n = normalize(v.n);
  let t = normalize(v.tangent.xyz);
  let mapped = normalize(t*m.x+cross(n,t)*v.tangent.w*m.y+n*m.z)*select(-1.0,1.0,front);
  return Pair(vec4f(c.rgb*(0.29+0.71*v.aux.x),1),vec4f(mapped,v.aux.y));
}
fn fold(p:vec2f) -> vec2f {
  return (1.0-abs(p.yx))*select(vec2f(-1),vec2f(1),p>=vec2f(0));
}
@fragment fn storeView(v:Surface,@builtin(front_facing) front:bool) -> Pair {
  let s = material(v,front);
  let n = s.data.xyz/dot(abs(s.data.xyz),vec3f(1));
  let oct = select(n.xy,fold(n.xy),n.z<0.0);
  // Store linear, signed view-space depth mapped to [0,1].
  let inv=capture.projection.x;
  let z=(1.0-inv-2.0*v.pos.z)/(1.0-inv-2.0*inv*v.pos.z);
  return Pair(s.color,vec4f(oct*0.5+0.5,0.5+0.5*z,s.data.w));
}
fn shade(c:vec3f,n:vec3f,leaf:f32) -> vec3f {
  let l=dot(g.light.xyz,n);
  return c*(vec3f(0.66,0.71,0.77)+vec3f(0.83,0.76,0.60)*(max(l,0.0)+leaf*max(-l,0.0)*0.48));
}
@fragment fn reference(v:Surface,@builtin(front_facing) front:bool) -> @location(0) vec4f {
  let s=material(v,front);
  return vec4f(shade(s.color.rgb,s.data.xyz,s.data.w),1);
}
@vertex fn full(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(select(-1.0,3.0,i==1u),select(-1.0,3.0,i==2u),0,1);
}
// Both attachments are coverage weighted. Reconstruct attributes after filtering.
@fragment fn mip(@builtin(position) p:vec4f) -> Pair {
  let uv=p.xy*2.0/vec2f(textureDimensions(diffuse));
  return Pair(textureSampleLevel(diffuse,linearS,uv,0),textureSampleLevel(normalTex,linearS,uv,0));
}
fn grid(d:vec3f) -> vec2f {
  return clamp((vec2f(d.x+d.z,d.x-d.z)/(abs(d.x)+max(d.y,0.001)+abs(d.z))+1.0)*5.5,vec2f(0),vec2f(10.99999));
}
fn indexOf(q:vec2f) -> i32 {return i32(q.x)+12*i32(q.y);}
fn gridDirection(id:i32,width:i32) -> vec3f {
  let q=vec2f(f32(id%width),f32(id/width))/f32(width-1)-0.5;
  let x=q.x+q.y;
  let z=q.x-q.y;
  return normalize(vec3f(x,1.0-abs(x)-abs(z),z));
}
fn direction(id:i32) -> vec3f {return gridDirection(id,12);}
struct Triangle {
  ids:vec3i,
  weights:vec3f,
}
fn triangle(q:vec2f,width:i32) -> Triangle {
  let f=fract(q);
  let k=i32(q.x)+width*i32(q.y);
  let middle=select(k+width,k+1,f.x>f.y);
  let w=vec3f(1.0-max(f.x,f.y),abs(f.x-f.y),min(f.x,f.y));
  return Triangle(vec3i(k,middle,k+width+1),w);
}
struct Card {
  @builtin(position) pos:vec4f,
  @location(0) plane:vec3f,
  @location(1) @interpolate(flat) eye:vec3f,
  @location(2) @interpolate(flat) info:vec3f,
  @location(3) @interpolate(flat) layers:vec3i,
  @location(4) @interpolate(flat) weights:vec3f,
  @location(5) @interpolate(flat) width:i32,
}
fn corner(i:u32) -> vec2f {
  return vec2f(f32(i%2u),f32(i/2u))*2.0-1.0;
}
@vertex fn card(@builtin(vertex_index) i:u32,@builtin(instance_index) j:u32) -> Card {
  let t=forest[j];
  let r=g.light.w*t.w;
  let eye=rotate(g.eye.xyz-center(t,j),-t.z)/r;
  // At ground level rotate the card around the trunk, not the canopy.
  // Keep the card upright until the camera climbs above the crown.
  let view=normalize(eye);
  let tilt=smoothstep(0.22,0.76,view.y);
  let axis=normalize(vec3f(view.x,view.y*tilt,view.z));
  // Keep the front edge of the root flare in front of the ground depth.
  let offset=(dot(g.root.xyz,axis)+g.root.w)*(1.0-tilt);
  let size=1.06+0.25*(1.0-smoothstep(1.45,2.9,length(eye)));
  let plane=basis(axis)*vec3f(corner(i)*size,offset);
  var clip=g.vp*vec4f(center(t,j)+rotate(plane,t.z)*r,1);
  if(g.param.x==2.0 || (g.param.x==1.0 && length(eye)*r<g.settings.x)){clip=vec4f(2,2,2,1);}
  let pixels=2.0*g.eye.w/max(length(eye),0.01);
  let q=grid(view);
  var tri=Triangle(vec3i(indexOf(round(q))),vec3f(1,0,0));
  var width=0;
  if(g.param.z<0.5){
    tri.ids=vec3i(i32(g.param.w));
  }
  if(pixels>=95.0){
    if(g.param.z>0.5){tri=triangle(q,12);}
    if(pixels>155.0 && g.param.x!=3.0){
      let n=slots[0];
      let dense=triangle(q*(f32(n-1)/11.0),n);
      let ids=dense.ids+vec3i(9);
      let available=vec3i(slots[ids.x],slots[ids.y],slots[ids.z]);
      let w=select(vec3f(0),dense.weights,available>=vec3i(0));
      // Never address a dense ID in the 144-layer base texture.
      if(dot(w,vec3f(1))>0.97){
        width=n;
        tri=Triangle(dense.ids,w);
      }
    }
    let power=select(1.6,1.15,width>12);
    let weights=pow(tri.weights,vec3f(power));
    tri.weights=weights/dot(weights,vec3f(1));
  }
  return Card(clip,plane,eye,vec3f(t.z,pixels,length(eye)*r),tri.ids,tri.weights,width);
}
fn readPair(uv:vec2f,id:i32,hi:i32,lod:f32) -> Pair {
  if(hi>=0){
    return Pair(textureSampleLevel(highC,linearS,uv,hi,lod+2.0),textureSampleLevel(highN,linearS,uv,hi,lod+2.0));
  }
  return Pair(textureSampleLevel(lowC,linearS,uv,id,lod),textureSampleLevel(lowN,linearS,uv,id,lod));
}
fn sampleView(v:Card,id:i32,lod:f32) -> vec4f {
  let b=basis(gridDirection(id,select(12,v.width,v.width>0)));
  var hi=-1;
  var inv=0.0;
  if(v.width>0){
    hi=slots[id+9];
    inv=f32(slots[hi+1])*0.00001;
  }
  let extent=sqrt(1.0-inv*inv);
  let p=v.plane*b;
  let ray=(v.eye-v.plane)*b;
  let slope=ray.xy/max(ray.z,0.01);
  // Evaluate the same 3D trunk axis in every capture. Empty texels near
  // the silhouette must not switch the ray back to the center plane.
  let above=v.plane.y-g.root.y;
  let lock=(1.0-smoothstep(0.29,0.64,above))*(1.0-smoothstep(0.24,0.72,normalize(v.eye).y));
  let axisPoint=vec3f(g.root.x,v.plane.y,g.root.z);
  let anchorZ=dot(axisPoint,b[2]);
  let startZ=anchorZ*lock;
  var origin=p.xy+(startZ-p.z)*slope;
  // A vertical plane intersects the ground at the center of the trunk.
  // Account for the curved front rim, which projects lower than that line.
  if(lock>0.0 && above<0.24){
    let side=dot(v.plane-g.root.xyz,basis(normalize(v.eye-g.root.xyz))[0]);
    let rim=sqrt(max(0.0,g.root.w*g.root.w-side*side));
    let front=rim*(1.0-smoothstep(0.035,0.24,above))*lock;
    origin.y+=front*(slope.y+origin.y*inv/(1.0-inv*startZ));
  }
  let uv=vec2f(0.5)+origin*extent/(1.0-inv*startZ)*vec2f(0.5,-0.5);
  var s=readPair(uv,id,hi,lod);
  var sampleUV=uv;
  if(v.info.y>95.0 && lock<0.999){
    let coarse=readPair(uv,id,hi,max(lod,1.5));
    let z=coarse.data.z/max(coarse.color.a,0.001)*2.0-1.0;
    let depth=mix(startZ,z,1.0-lock);
    let shifted=vec2f(0.5)+(origin+slope*(depth-startZ))*extent/(1.0-inv*depth)*vec2f(0.5,-0.5);
    let hit=readPair(shifted,id,hi,lod);
    if(coarse.color.a>0.05 && hit.color.a>0.15 && abs(hit.data.z/hit.color.a*2.0-1.0-z)<0.28){s=hit;sampleUV=shifted;}
  }
  let a=max(s.color.a,0.001);
  let oct=s.data.xy/a*2.0-1.0;
  let nz=1.0-abs(oct.x)-abs(oct.y);
  let n=normalize(vec3f(select(oct,fold(oct),nz<0.0),nz));
  var lit=shade(s.color.rgb,rotate(n,v.info.x),s.data.w/a);
  if(v.info.y>155.0 && g.param.z>0.5 && a>0.05){
    // Test reconstructed surface against the closest sun-facing depth layer.
    let depth=s.data.z/a*2.0-1.0;
    let point=b*vec3f((sampleUV-0.5)*vec2f(2,-2)*(1.0-inv*depth)/extent,depth);
    let sun=rotate(g.light.xyz,-v.info.x);
    let layer=indexOf(round(grid(sun)));
    let lightP=point*basis(direction(layer));
    let lightUV=lightP.xy*vec2f(0.5,-0.5)+0.5;
    let blocker=readPair(lightUV,layer,-1,1.0);
    let delta=blocker.data.z/max(blocker.color.a,0.001)*2.0-1.0-lightP.z;
    lit*=1.0-0.23*blocker.color.a*smoothstep(0.035,0.13,delta);
  }
  return vec4f(lit,s.color.a);
}
@fragment fn impostor(v:Card) -> @location(0) vec4f {
  let lod=log2(256.0/max(v.info.y,1.0))-0.4;
  var c=vec4f(0);
  for(var i=0;i<3;i++){
    if(v.weights[i]>0.0){c+=sampleView(v,v.layers[i],lod)*v.weights[i];}
  }
  if(c.a<clamp(0.37-lod*0.047,0.12,0.39)){discard;}
  let ray=rotate(normalize(v.plane-v.eye),v.info.x);
  let fog=fogAmount(v.info.z);
  return vec4f(mix(c.rgb/c.a,horizon(ray),fog),1);
}
fn hash2(p:vec2f) -> f32 {
  let v=fract(p.xyx*vec3f(0.1031,0.1030,0.0973));
  let w=v+dot(v,v.yzx+33.33);
  return fract((w.x+w.y)*w.z);
}
fn noise2(p:vec2f) -> f32 {
  let i=floor(p);
  let a=fract(p);
  let f=a*a*(3.0-2.0*a);
  return mix(mix(hash2(i),hash2(i+vec2f(1,0)),f.x),
             mix(hash2(i+vec2f(0,1)),hash2(i+1.0),f.x),f.y);
}
fn horizon(ray:vec3f) -> vec3f {
  return mix(vec3f(0.74,0.82,0.86),vec3f(1.0,0.89,0.68),pow(max(dot(ray,g.light.xyz),0.0),4.0));
}
fn fogAmount(dist:f32) -> f32 {
  let density=0.5/(530.0+max(0.0,g.eye.y)*5.5);
  return 1.0-exp(-max(dist-32.0,0.0)*density);
}
fn mist(c:vec3f,p:vec3f) -> vec3f {
  let ray=p-g.eye.xyz;
  return mix(c,horizon(normalize(ray)),fogAmount(length(ray)));
}
struct SkyOut { @builtin(position) pos:vec4f, @location(0) ray:vec3f }
@vertex fn skyVertex(@builtin(vertex_index) i:u32) -> SkyOut {
  let p=vec4f(select(-1.0,3.0,i==1u),select(-1.0,3.0,i==2u),0.999999,1);
  let w=g.inverseVP*p;
  return SkyOut(p,w.xyz/w.w-g.eye.xyz);
}
@fragment fn skyColor(v:SkyOut) -> @location(0) vec4f {
  let ray=normalize(v.ray);
  let sun=max(dot(ray,g.light.xyz),0.0);
  let h=max(ray.y,0.0);
  let sky=mix(horizon(ray),vec3f(0.22,0.48,0.72),1.0-exp(-3.6*h));
  let q=ray.xz/(0.12+h)*1.9;
  let clouds=smoothstep(0.50,0.81,noise2(q)*0.6+noise2(q*2.7)*0.27+noise2(q*6.2)*0.13);
  let air=mix(sky,vec3f(0.995,0.967,0.91),clouds*smoothstep(0.0,0.21,h)*0.88);
  return vec4f(air+vec3f(1,0.84,0.58)*(0.26*pow(sun,24.0)+smoothstep(0.9998,0.99991,sun)),0);
}
const N=865u;
fn gridAxis(x:f32) -> f32 {
  let a=abs(x);
  var k=a*0.5;
  if(a>256.0){ k=128.0+(a-256.0)/8.0; }
  if(a>1152.0){ k=240.0+(a-1152.0)/48.0; }
  return 432.0+sign(x)*min(k,431.999);
}
struct Ground { @builtin(position) pos:vec4f, @location(0) world:vec3f, @location(1) normal:vec3f }
@vertex fn ground(@builtin(vertex_index) i:u32) -> Ground {
  let p=land[i].xyz;
  let dx=land[min(i+1u,N*N-1u)].xyz-land[max(1u,i)-1u].xyz;
  let dz=land[min(i+N,N*N-1u)].xyz-land[max(N,i)-N].xyz;
  return Ground(g.vp*vec4f(p,1),p,normalize(cross(dz,dx)));
}
@fragment fn floorColor(v:Ground) -> @location(0) vec4f {
  let p=v.world.xz;
  let n=normalize(v.normal);
  let d=distance(g.eye.xyz,v.world);
  let warp=vec2f(noise2(p*0.036),noise2(p*0.045+5.0))*4.0;
  let earth=noise2((p+warp)*0.09)*0.5+noise2(p*0.43)*0.24+noise2(p*0.024)*0.26;
  let loam=mix(vec3f(0.255,0.185,0.137),vec3f(0.63,0.487,0.32),smoothstep(0.13,0.89,earth));
  let stone=mix(vec3f(0.31,0.285,0.25),vec3f(0.61,0.58,0.52),noise2(p*0.74));
  let exposed=smoothstep(0.035,0.135,1.0-n.y+0.06*noise2(p*0.23));
  let fine=(noise2(p*8.5)-0.5)*(1.0-smoothstep(10.0,75.0,d));
  let grain=fine+(noise2(p*1.55)-0.5)*0.7*(1.0-smoothstep(60.0,240.0,d));
  let light=0.55+0.61*max(0.0,dot(n,g.light.xyz))+0.29*grain;
  let shade=1.0-0.52*exp(-dot(p,p)*0.24);
  return vec4f(mist(mix(loam,stone,exposed)*light*shade,v.world),0);
}
// Project each tree onto a patch of the existing ground mesh. Reusing the
// same index diagonal and vertex positions avoids floating shadow quads.
struct Shadow { @builtin(position) pos:vec4f, @location(0) uv:vec2f, @location(1) @interpolate(flat) id:i32, @location(2) @interpolate(flat) alpha:f32 }
@vertex fn shadow(@builtin(vertex_index) i:u32,@builtin(instance_index) j:u32) -> Shadow {
  let idx=shadowList[j];
  let t=forest[idx];
  let c=center(t,idx);
  let axis=rotate(g.light.xyz,-t.z);
  let id=indexOf(round(grid(axis)));
  let b=basis(direction(id));
  let mid=t.xy-g.light.xz*(g.param.y*t.w/g.light.y);
  let base=vec2i(round(vec2f(gridAxis(mid.x),gridAxis(mid.y))))-vec2i(8);
  let ij=clamp(base+vec2i(vec2u(i%17u,i/17u)),vec2i(0),vec2i(864));
  let world=land[ij.x+865*ij.y].xyz;
  let local=rotate(world-c,-t.z);
  let plane=local-axis*dot(local,b[2])/max(0.1,dot(axis,b[2]));
  let q=(plane*b).xy/(g.light.w*t.w);
  let fade=1.0-smoothstep(175.0,310.0,length(g.eye.xyz-c));
  return Shadow(g.vp*vec4f(world,1),q*vec2f(0.5,-0.5)+0.5,id,fade);
}
@fragment fn shadeGround(v:Shadow) -> @location(0) vec4f {
  if(any(abs(v.uv-0.5)>vec2f(0.5))){discard;}
  let a=textureSampleLevel(lowC,linearS,v.uv,v.id,1.25).a;
  return vec4f(0.055,0.115,0.10,a*0.61*v.alpha);
}
