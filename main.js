import {PerspectiveCamera,WebGPUCoordinateSystem,Matrix4,Vector3,Frustum,Sphere} from 'three'
import {OrbitControls} from 'orbit'
import {loadTree,gridToDir,dirToGrid} from 'tree'

const $=id=>document.getElementById(id)
const canvas=document.querySelector('canvas')
const bytes=s=>Uint8Array.fromBase64?Uint8Array.fromBase64(s):Uint8Array.from(atob(s),c=>c.charCodeAt(0))
const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
if(!adapter) throw Error('WebGPU is unavailable. Open in Chrome with hardware acceleration enabled.')
const device=await adapter.requestDevice()
device.lost.then(info=>window.onerror('GPU lost: '+info.message))
device.onuncapturederror=e=>window.onerror(e.error.message)
const ctx=canvas.getContext('webgpu'), format=navigator.gpu.getPreferredCanvasFormat()
ctx.configure({device,format,alphaMode:'opaque'})
const source=document.querySelector('#shader')?.textContent || await fetch('./trees.wgsl').then(r=>r.text())
const module=device.createShaderModule({code:source})
const loading=(window.model ? Promise.resolve(bytes(window.model).buffer) : fetch('./realistic_tree.glb').then(r=>r.arrayBuffer())).then(loadTree)
const issues=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error')
if(issues.length) throw Error(issues.map(m=>m.lineNum+' '+m.message).join('\n'))
const layout=[{arrayStride:56,attributes:['float32x3','float32x3','float32x4','float32x2','float32x2'].map((format,shaderLocation)=>({format,shaderLocation,offset:[0,12,24,40,48][shaderLocation]}))}]
const mrt=[{format:'rgba8unorm'},{format:'rgba8unorm'}]
function pipeline(vertex,fragment,targets=[{format}]){
  const strip=['card'].includes(vertex)
  return device.createRenderPipelineAsync({
    label:vertex,layout:'auto',vertex:{module,entryPoint:vertex,buffers:['bake','mesh'].includes(vertex)?layout:[]},
    fragment:{module,entryPoint:fragment,targets},primitive:{topology:strip?'triangle-strip':'triangle-list'},
    depthStencil:vertex==='full'?undefined:{format:'depth24plus',depthWriteEnabled:vertex!=='shadow',depthCompare:vertex==='shadow'?'less-equal':'less'}
  })
}
const [baker,downsample,mesh,card,ground,shadow,sky,tree]=await Promise.all([
  pipeline('bake','storeView',mrt),pipeline('full','mip',mrt),pipeline('mesh','reference'),
  pipeline('card','impostor'),pipeline('ground','floorColor'),
  pipeline('shadow','shadeGround',[{format,blend:{color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}}}]),pipeline('skyVertex','skyColor'),loading
])
const B=GPUBufferUsage,T=GPUTextureUsage
function buffer(data,usage){
  const b=device.createBuffer({size:data.byteLength,usage:usage|B.COPY_DST})
  device.queue.writeBuffer(b,0,data)
  return b
}
function group(p,entries){
  return device.createBindGroup({layout:p.getBindGroupLayout(0),entries:Object.entries(entries).map(([binding,resource])=>({binding:+binding,resource:resource instanceof GPUBuffer?{buffer:resource}:resource}))})
}
const filter={minFilter:'linear',magFilter:'linear',mipmapFilter:'linear'}
const smooth=device.createSampler(filter)
const repeat=device.createSampler({...filter,addressModeU:'repeat',addressModeV:'repeat'})
// Intersect the lower trunk with a horizontal plane. The canopy bounding
// sphere is asymmetric, so its center is not the tree's ground pivot.
function trunkSection(y){
  let x0=Infinity,z0=Infinity,x1=-Infinity,z1=-Infinity
  for(const {geometry,leaf} of tree.parts){
    if(leaf)continue
    const pos=geometry.attributes.position,idx=geometry.index.array
    for(let i=0;i<idx.length;i++){
      const a=idx[i],b=idx[i%3===2?i-2:i+1]
      const ya=pos.getY(a),yb=pos.getY(b)
      if((ya<y)===(yb<y))continue
      const f=(y-ya)/(yb-ya)
      const x=pos.getX(a)+(pos.getX(b)-pos.getX(a))*f
      const z=pos.getZ(a)+(pos.getZ(b)-pos.getZ(a))*f
      x0=Math.min(x0,x); x1=Math.max(x1,x)
      z0=Math.min(z0,z); z1=Math.max(z1,z)
    }
  }
  if(!Number.isFinite(x0))throw Error('No trunk cross section')
  return {pivot:new Vector3((x0+x1)/2,tree.box.min.y+0.22,(z0+z1)/2).sub(tree.center),radius:((x1-x0)+(z1-z0))/4}
}
const root=trunkSection(tree.box.min.y+0.075*tree.radius).pivot
const rootRadius=trunkSection(tree.box.min.y+0.22).radius/tree.radius
const anchor=[...root.toArray().map(x=>x/tree.radius),rootRadius]
const globals=buffer(new Float32Array(52),B.UNIFORM)
const density=$('density')
const requested=new URLSearchParams(location.search).get('grid')
if([...density.options].some(o=>o.value===requested))density.value=requested
let side=+density.value
// Entry 0 stores grid width. From entry 9 each ID maps to a slot or -1.
// Entries 1..8 hold each slot's quantized radius / capture distance.
const slots=new Int32Array(9+89*89).fill(-1)
slots[0]=side
const lookup=buffer(slots,B.STORAGE)
const forest=device.createBuffer({size:16000000,usage:B.STORAGE|B.COPY_DST})
// Three concentric grid densities share the same rows and triangle diagonal.
// Root sampling and shadow patches use these exact triangles.
const R=432,N=2*R+1
function axis(i){
  const a=Math.abs(i)
  return Math.sign(i)*(a<=128?a*2:a<=240?256+(a-128)*8:1152+(a-240)*48)
}
function cell(x){
  const a=Math.abs(x)
  return R+Math.sign(x)*Math.min(R-0.001,a<=256?a/2:a<=1152?128+(a-256)/8:240+(a-1152)/48)
}
function hash(x,z){
  let h=Math.imul(x,374761393)+Math.imul(z,668265263)
  h=Math.imul(h^(h>>>13),1274126177)
  return ((h^(h>>>16))>>>0)/2147483648-1
}
const ease=x=>x*x*(3-2*x)
function noise(x,z){
  const i=Math.floor(x),j=Math.floor(z),u=ease(x-i),v=ease(z-j)
  return (hash(i,j)*(1-u)+hash(i+1,j)*u)*(1-v)+(hash(i,j+1)*(1-u)+hash(i+1,j+1)*u)*v
}
function relief(x,z){
  const r=Math.sqrt(x*x+z*z)
  if(r<=8)return 0
  const ramp=ease(Math.min(1,(r-8)/42))
  const hills=13*noise(x/91+0.4,z/91+2.7)+4*noise(x/42+19,z/42+11)+1.2*noise(x/19,z/19+8)
  const ridges=54*noise(x/340+4.2,z/340+9.5)+140*noise(x/1350+6,z/1350+2)
  return ramp*(hills+Math.min(1,r/550)*ridges)+Math.min(1,r/1800)*r*0.038
}
const land=new Float32Array(N*N*4)
const coords=Float32Array.from({length:N},(_,i)=>axis(i-R))
for(let z=0;z<N;z++)for(let x=0;x<N;x++){
  const k=4*(z*N+x)
  land[k]=coords[x]
  land[k+1]=relief(coords[x],coords[z])
  land[k+2]=coords[z]
}
function heightAt(x,z){
  const a=cell(x),b=cell(z),i=Math.floor(a),j=Math.floor(b)
  const u=a-i,v=b-j,k=(i+j*N)*4+1
  const l=land[k],r=land[k+4],d=land[k+4*N],h=land[k+4*N+4]
  return u+v<=1?l+(r-l)*u+(d-l)*v:h+(d-h)*(1-u)+(r-h)*(1-v)
}
function gridIndices(size,stride){
  const idx=new Uint32Array(size*size*6)
  let n=0
  for(let z=0;z<size;z++)for(let x=0;x<size;x++){
    const k=z*stride+x
    idx[n++]=k;idx[n++]=k+stride;idx[n++]=k+1
    idx[n++]=k+1;idx[n++]=k+stride;idx[n++]=k+stride+1
  }
  return buffer(idx,B.INDEX)
}
const terrain=buffer(land,B.STORAGE),groundIndices=gridIndices(N-1,N)
const patchIndices=gridIndices(16,17)
const elevations=new Float32Array(1000000)
const altitude=device.createBuffer({size:elevations.byteLength,usage:B.STORAGE|B.COPY_DST})
const shadowList=device.createBuffer({size:65536,usage:B.STORAGE|B.COPY_DST})
const meshList=device.createBuffer({size:65536,usage:B.STORAGE|B.COPY_DST})
const shadowIDs=new Uint32Array(16384)
const nearIDs=new Uint32Array(16384)
function drawLand(pass){
  pass.setPipeline(ground)
  pass.setBindGroup(0,floorBind)
  pass.setIndexBuffer(groundIndices,'uint32')
  pass.drawIndexed(6*(N-1)*(N-1))
}

const images=new Map()
function image(tex){
  const img=tex.image
  if(!images.has(img)){
    const size=[img.width,img.height]
    const gpu=device.createTexture({size,format:'rgba8unorm',usage:T.TEXTURE_BINDING|T.COPY_DST|T.RENDER_ATTACHMENT})
    device.queue.copyExternalImageToTexture({source:img},{texture:gpu},size)
    images.set(img,gpu.createView())
  }
  return images.get(img)
}
const parts=tree.parts.map(({geometry,map,normalMap,leaf},i)=>{
  const {position,normal,tangent,uv}=geometry.attributes
  const ao=bytes(window.ao[i])
  if(ao.length!==position.count) throw Error('Unexpected AO vertex count')
  const vertices=new Float32Array(position.count*14)
  for(let j=0;j<position.count;j++){
    const p=new Vector3().fromBufferAttribute(position,j).sub(tree.center)
    vertices.set([p.x,p.y,p.z,normal.getX(j),normal.getY(j),normal.getZ(j),tangent.getX(j),tangent.getY(j),tangent.getZ(j),tangent.getW(j),uv.getX(j),uv.getY(j),ao[j]/255,+leaf],j*14)
  }
  const maps={1:repeat,2:image(map),3:image(normalMap)}
  return {vertices:buffer(vertices,B.VERTEX),indices:buffer(new Uint32Array(geometry.index.array),B.INDEX),count:geometry.index.count,
    maps,bind:group(mesh,{0:globals,...maps,10:forest,11:altitude,14:meshList})}
})
function drawParts(pass,p,bindings,ids){
  pass.setPipeline(p)
  parts.forEach((part,i)=>{
    pass.setBindGroup(0,bindings?bindings[i]:part.bind)
    pass.setVertexBuffer(0,part.vertices)
    pass.setIndexBuffer(part.indices,'uint32')
    pass.drawIndexed(part.count,ids.length)
  })
}
const depth=(w,h)=>device.createTexture({size:[w,h],format:'depth24plus',usage:T.RENDER_ATTACHMENT})
const depthTarget=view=>({view,depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'discard'})
const target=view=>({view,clearValue:[0,0,0,0],loadOp:'clear',storeOp:'store'})
function cache(size,layers){
  const levels=Math.log2(size)+1
  const textures=mrt.map(()=>device.createTexture({size:[size,size,layers],format:'rgba8unorm',mipLevelCount:levels,usage:T.TEXTURE_BINDING|T.RENDER_ATTACHMENT}))
  return {textures,levels,depth:depth(size,size).createView(),views:textures.map(t=>t.createView({dimension:'2d-array'})),passes:[]}
}
const low=cache(256,144),high=cache(1024,8)
// Each physical slot owns its own uniform. Reusing a slot never creates
// another GPU buffer or bind group, regardless of the number of angles.
function captureBindings(){
  const capture=buffer(new Float32Array(8),B.UNIFORM)
  return {capture,bindings:parts.map(p=>group(baker,{...p.maps,4:capture}))}
}
function bake(encoder,pool,layer,id,inv=0){
  const width=pool===low?12:side
  const dir=gridToDir((id%width)/(width-1),Math.floor(id/width)/(width-1))
  pool.captures??=[]
  const view=pool.captures[layer]??=captureBindings()
  device.queue.writeBuffer(view.capture,0,new Float32Array([...dir.toArray(),tree.radius,inv,0,0,0]))
  const passes=pool.passes[layer]??=[]
  for(let m=0;m<pool.levels;m++){
    if(!passes[m]){
      const pair=pool.textures.map(t=>t.createView({dimension:'2d',baseArrayLayer:layer,arrayLayerCount:1,baseMipLevel:m,mipLevelCount:1}))
      const prev=passes[m-1]?.pair
      passes[m]={pair,bind:m?group(downsample,{1:smooth,2:prev[0],3:prev[1]}):null}
    }
    const {pair,bind}=passes[m]
    const pass=encoder.beginRenderPass({colorAttachments:pair.map(target),depthStencilAttachment:m?undefined:depthTarget(pool.depth)})
    if(!m) drawParts(pass,baker,view.bindings,[0])
    else {
      pass.setPipeline(downsample)
      pass.setBindGroup(0,bind)
      pass.draw(3)
    }
    pass.end()
  }
}
const cards=group(card,{0:globals,1:smooth,5:low.views[0],6:low.views[1],7:high.views[0],8:high.views[1],9:lookup,10:forest,11:altitude})
const floorBind=group(ground,{0:globals,12:terrain})
const skyBind=group(sky,{0:globals})
const shadowBind=group(shadow,{0:globals,1:smooth,5:low.views[0],10:forest,11:altitude,12:terrain,13:shadowList})
const camera=new PerspectiveCamera(40,1,0.5,50000)
camera.coordinateSystem=WebGPUCoordinateSystem
const controls=new OrbitControls(camera,canvas)
controls.enableDamping=true
controls.maxPolarAngle=Math.PI*0.499
controls.minDistance=13
controls.maxDistance=22000
controls.autoRotateSpeed=0.75
controls.enablePan=false
function reset(){
  controls.target.set(0,7.6,0)
  camera.position.set(16,11,24)
  controls.update()
}
function vista(){
  if($('mode').selectedIndex===2)$('mode').selectedIndex=1
  if(+$('count').value===1)$('count').value='1000'
  controls.target.set(0,6,0)
  camera.position.set(57,34,87)
  controls.update()
}
$('vista').onclick=vista
const cutoff=$('distance')
function updateCutoff(){
  cutoff.disabled=$('mode').selectedIndex!==1
  $('meters').textContent=cutoff.value+' m'
}
cutoff.oninput=updateCutoff
$('mode').onchange=updateCutoff
updateCutoff()
if(new URLSearchParams(location.search).has('orbitTest'))reset()
else vista()
$('reset').onclick=reset
$('spin').onclick=()=>{controls.autoRotate=!controls.autoRotate; $('spin').textContent=controls.autoRotate?'Pause orbit':'Auto orbit'}
$('wide').onclick=()=>{
  if($('mode').selectedIndex===2)$('mode').selectedIndex=1
  if(+$('count').value===1)$('count').value='1000'
  controls.target.set(0,7.6,0)
  const distance=Math.min(21000,Math.sqrt(+$('count').value)*23)
  camera.position.set(0,distance*0.87,distance*0.56)
  controls.update()
}
window.addEventListener('keydown',e=>{
  if(e.key.toLowerCase()==='h') document.querySelectorAll('aside,footer').forEach(el=>el.hidden=!el.hidden)
})
let screenDepth
function resize(){
  const scale=Math.min(devicePixelRatio,1.5,device.limits.maxTextureDimension2D/Math.max(innerWidth,innerHeight))
  canvas.width=Math.max(1,innerWidth*scale)
  canvas.height=Math.max(1,innerHeight*scale)
  camera.aspect=canvas.width/canvas.height
  camera.updateProjectionMatrix()
  screenDepth?.destroy()
  screenDepth=depth(canvas.width,canvas.height)
}
resize()
window.addEventListener('resize',resize)
// Generate only requested tiles. Keep the center tree as instance zero.
const tiles=[],trees=new Float32Array(4000000)
const height=-root.y
trees.set([-root.x,-root.z,0,1])
device.queue.writeBuffer(forest,0,trees,0,4)
let generated=1,seed=314159
const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
const order=[]
for(let x=-20;x<=20;x++) for(let z=-20;z<=20;z++) order.push([x,z])
order.sort(([x,z],[a,b])=>x*x+z*z-a*a-b*b)
function grow(n){
  const begin=generated
  for(let batch=0;batch<16 && generated<n;batch++){
    const [x,z]=order[tiles.length]
    const start=generated
    let minY=Infinity,maxY=-Infinity
    for(let j=0;j<1024 && generated<1000000;j++){
      const u=(32*x+j%32-16+0.91*(random()-0.5))*14
      const v=(32*z+Math.floor(j/32)-16+0.91*(random()-0.5))*14
      if(u*u+v*v<23*23)continue
      // Leave irregular glades instead of an obvious lattice.
      const patch=noise(u/68+2.2,v/68-1.5)
      if(random()<0.07+Math.max(0,0.26-patch)*0.68)continue
      const yaw=random()*Math.PI*2,s=0.66+random()*0.56
      elevations[generated]=heightAt(u,v)
      minY=Math.min(minY,elevations[generated])
      maxY=Math.max(maxY,elevations[generated])
      trees.set([u-s*(root.x*Math.cos(yaw)+root.z*Math.sin(yaw)),v-s*(root.z*Math.cos(yaw)-root.x*Math.sin(yaw)),yaw,s],4*generated++)
    }
    tiles.push({start,end:generated,bounds:new Sphere(new Vector3(x*448,(minY+maxY)/2+8,z*448),Math.hypot(347,(maxY-minY)/2+14))})
  }
  if(generated>begin)device.queue.writeBuffer(altitude,begin*4,elevations,begin,generated-begin)
  if(generated>begin) device.queue.writeBuffer(forest,begin*16,trees,begin*4,(generated-begin)*4)
}
const inverse=new Matrix4(),vp=new Matrix4(),frustum=new Frustum(),point=new Vector3()
const resident=new Set(),owners=new Int32Array(8).fill(-1)
density.onchange=()=>{
  side=+density.value
  owners.fill(-1)
  slots.fill(-1)
  slots[0]=side
  device.queue.writeBuffer(lookup,0,slots)
}
let cursor=0,frames=0,last=performance.now(),fps=0,first=0,readyAt=0
// Optional paired silhouette test. Readback is confined to ?orbitTest=1.
const test=new URLSearchParams(location.search).has('orbitTest')
let step=0,results=[],report=''
const W=1024,H=768
// Compare the upper 64% of the frame, excluding the lower trunk and ground.
// Track changes in canopy coverage vs the GLB at the same angular velocity.
const canopySize=W*Math.floor(H*0.64)
const previous=test && new Uint8Array(canopySize)
const firstMask=test && new Uint8Array(canopySize)
let area=0,mismatch=0
const jumps=[]
function scoreCanopy(data){
  let changed=0,reference=0
  for(let i=0;i<canopySize;i++){
    const a=data[4*i+3]!==0,b=data[4*(W*H+i)+3]!==0
    const bits=Number(a)+2*Number(b)
    if(a||b)area++
    if(a!==b)mismatch++
    if(!step)firstMask[i]=bits
    else{
      const delta=previous[i]^bits
      changed+=delta>>1
      reference+=delta&1
    }
    previous[i]=bits
  }
  if(step)jumps.push(changed-reference)
  if(step===359){
    let wrap=0
    for(let i=0;i<canopySize;i++){
      const d=previous[i]^firstMask[i]
      wrap+=(d>>1)-(d&1)
    }
    jumps.push(wrap)
  }
}
const mask=test && device.createTexture({size:[W,H],format,usage:T.COPY_SRC|T.RENDER_ATTACHMENT})
const depthMask=test && depth(W,H)
const readback=test && device.createBuffer({size:W*H*8,usage:B.MAP_READ|B.COPY_DST})
function capturePair(encoder){
  for(let i=0;i<2;i++){
    const pass=encoder.beginRenderPass({colorAttachments:[target(mask.createView())],depthStencilAttachment:depthTarget(depthMask.createView())})
    // Hold ground depth constant and leave the background mask at zero.
    drawLand(pass)
    if(i===0)drawParts(pass,mesh,null,[0])
    else {
      pass.setPipeline(card)
      pass.setBindGroup(0,cards)
      pass.draw(4)
    }
    pass.end()
    encoder.copyTextureToBuffer({texture:mask},{buffer:readback,offset:W*H*4*i,bytesPerRow:W*4},[W,H])
  }
}
async function scorePair(){
  await readback.mapAsync(GPUMapMode.READ)
  const data=new Uint8Array(readback.getMappedRange())
  function scan(offset){
    let bottom=0,x=0,n=0
    for(let y=H-1;y>=0;y--){
      if(bottom && y<bottom-65)break
      for(let col=0;col<W;col++){
        if(!data[(offset+y*W+col)*4+3])continue
        if(!bottom)bottom=y
        if(y<=bottom-18){x+=col;n++}
      }
    }
    if(!n)throw Error('Empty trunk mask at '+step)
    return [x/n,bottom]
  }
  const [x,y]=scan(0),[u,v]=scan(W*H)
  scoreCanopy(data)
  readback.unmap()
  results.push({angle:step,dx:u-x,dy:v-y,error:Math.hypot(u-x,v-y)})
  if(++step===360){
    const worst=results.reduce((a,b)=>a.error>b.error?a:b)
    const mean=results.reduce((s,r)=>s+r.error,0)/360
    const peak=Math.max(...results.map((r,i)=>Math.abs(r.dx-results[(i+359)%360].dx)))
    report='360° · 360 pairs at 1024×768\nMean '+mean.toFixed(2)+' px · worst '+worst.error.toFixed(2)+' px at '+worst.angle+'°\nWorst Δx '+worst.dx.toFixed(2)+' Δy '+worst.dy+' · max x step '+peak.toFixed(2)
    jumps.sort((a,b)=>a-b)
    report+='\nCanopy mismatch '+(100*mismatch/area).toFixed(2)+'%\nExcess changed px p95 '+jumps[341]+' · max '+jumps[359]
  }
  requestAnimationFrame(frame)
}

function frame(now){
  if(window.failed)return
  const measuring=test && resident.size===144 && step<360
  if(test){
    controls.enabled=false
    density.disabled=true
    camera.aspect=W/H
    camera.updateProjectionMatrix()
    const a=step*Math.PI/180
    camera.position.set(Math.sin(a)*Math.hypot(16,24),11,Math.cos(a)*Math.hypot(16,24))
    camera.lookAt(controls.target)
  }else{
    controls.update()
    const floor=heightAt(camera.position.x,camera.position.z)+2
    if(camera.position.y<floor){
      camera.position.y=floor
      camera.lookAt(controls.target)
    }
  }
  camera.updateMatrixWorld()
  vp.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse)
  frustum.setFromProjectionMatrix(vp,WebGPUCoordinateSystem)
  const eye=camera.position,scale=(test?H:canvas.height)*camera.projectionMatrix.elements[5]/2
  const angle=+$('sun').value*Math.PI/180
  const sun=new Vector3(Math.sin(angle),0.92,Math.cos(angle)).normalize()
  const mode=test?0:$('mode').selectedIndex,n=test?1:mode===2?1:+$('count').value
  $('count').disabled=mode===2
  const limit=+cutoff.value
  cutoff.disabled=mode!==1
  grow(n)
  const active=[],near=[],candidates=[],distances=new Map()
  let fallback=0,shadowCount=0
  const count=resident.size===144?Math.min(n,generated):1
  function inspect(i){
    const k=i*4,s=trees[k+3],yaw=trees[k+2]
    point.set(trees[k],elevations[i]+height*s,trees[k+1])
    const distance=point.distanceTo(eye)
    if(distance<310)shadowIDs[shadowCount++]=i
    const pixels=scale*2*tree.radius*s/distance
    const useMesh=mode===2 || (mode===1 && distance<limit)
    if(useMesh) near.push(i)
    if(useMesh && i)return
    if(i && (pixels<=155 || mode===3 || !frustum.containsPoint(point)))return
    point.subVectors(eye,point).normalize()
    const d={x:point.x*Math.cos(yaw)-point.z*Math.sin(yaw),y:point.y,z:point.x*Math.sin(yaw)+point.z*Math.cos(yaw)}
    const uv=dirToGrid(d)
    if(i===0)fallback=Math.round(uv[0]*11)+12*Math.round(uv[1]*11)
    if(useMesh || pixels<=155 || mode===3)return
    const [u,v]=uv.map(x=>Math.min(side-1.00001,Math.max(0,x*(side-1))))
    const a=Math.floor(u)+Math.floor(v)*side,x=u%1,y=v%1
    const triangle=[[a,1-Math.max(x,y)],[a+(x>y?1:side),Math.abs(x-y)],[a+side+1,Math.min(x,y)]]
    const ids=triangle.filter(pair=>pair[1]>0.0001).sort((a,b)=>b[1]-a[1]).map(pair=>pair[0])
    candidates.push({ids,pixels})
  }
  inspect(0)
  const range=Math.max(310,limit,scale*2*tree.radius*1.24/155)
  for(const tile of tiles){
    if(tile.start>=count)break
    if(!frustum.intersectsSphere(tile.bounds))continue
    active.push(tile)
    if(tile.bounds.distanceToPoint(eye)<range)
      for(let i=tile.start;i<Math.min(tile.end,count);i++)inspect(i)
  }
  // Reserve complete view triangles. Eight unrelated high-weight directions
  // could otherwise occupy the cache without covering a single nearby tree.
  candidates.sort((a,b)=>b.pixels-a.pixels)
  for(const candidate of candidates){
    const missing=candidate.ids.filter(id=>!distances.has(id))
    if(distances.size+missing.length>owners.length)continue
    for(const id of missing)distances.set(id,Math.min(0.72,candidate.pixels/(2*scale)))
    if(distances.size===owners.length)break
  }
  const ids=[...distances.keys()]
  const encoder=device.createCommandEncoder()
  const [su,sv]=dirToGrid(sun).map(x=>Math.round(x*11))
  const sunId=su+sv*12
  const todo=[fallback,sunId]
  for(let j=0;j<3 && resident.size<144;j++){
    while(resident.has(cursor))cursor++
    const id=todo.find(id=>!resident.has(id))??cursor
    bake(encoder,low,id,id)
    resident.add(id)
  }
  // A quick camera turn can replace the entire nearest triangle in one frame.
  // Keep steady forest work bounded when several trees need fresh views.
  const budget=Math.max(2,candidates[0]?.ids.length??0)
  let baked=0
  for(const id of ids){
    const inv=Math.round(distances.get(id)*100000)
    let slot=slots[id+9]
    if(slot>=0 && Math.abs(slots[slot+1]-inv)<5500)continue
    if(slot<0)slot=owners.indexOf(-1)
    if(slot<0)slot=owners.findIndex(old=>!ids.includes(old))
    if(owners[slot]>=0)slots[owners[slot]+9]=-1
    owners[slot]=id
    slots[id+9]=slot
    slots[slot+1]=inv
    bake(encoder,high,slot,id,inv/100000)
    if(++baked===budget)break
  }
  if(baked)device.queue.writeBuffer(lookup,0,slots,0,9+side*side)
  const ready=resident.size===144
  if(near.length){
    nearIDs.set(near)
    device.queue.writeBuffer(meshList,0,nearIDs,0,near.length)
  }
  if(shadowCount)device.queue.writeBuffer(shadowList,0,shadowIDs,0,shadowCount)
  device.queue.writeBuffer(globals,0,new Float32Array([...vp.elements,...eye.toArray(),scale,...sun.toArray(),tree.radius,mode,height,+ready,fallback,...anchor,limit,0,0,0,...inverse.copy(vp).invert().elements]))
  let submitted=0
  const pass=encoder.beginRenderPass({colorAttachments:[{...target(ctx.getCurrentTexture().createView()),clearValue:[0.81,0.85,0.81,1]}],depthStencilAttachment:depthTarget(screenDepth.createView())})
  function drawCards(){
    pass.setPipeline(card)
    pass.setBindGroup(0,cards)
    pass.draw(4)
    submitted++
    for(const tile of active){
      const instances=Math.min(tile.end,count)-tile.start
      pass.draw(4,instances,0,tile.start)
      submitted+=instances
    }
  }
  pass.setPipeline(sky)
  pass.setBindGroup(0,skyBind)
  pass.draw(3)
  drawLand(pass)
  if(shadowCount){
    pass.setPipeline(shadow)
    pass.setBindGroup(0,shadowBind)
    pass.setIndexBuffer(patchIndices,'uint32')
    pass.drawIndexed(16*16*6,shadowCount)
  }
  if(near.length)drawParts(pass,mesh,null,near)
  if(mode!==2)drawCards()
  pass.end()
  if(measuring)capturePair(encoder)
  device.queue.submit([encoder.finish()])
  if(!frames && !first)device.queue.onSubmittedWorkDone().then(()=>{first=Math.round(performance.now())})
  if(ready&&!readyAt) {
    readyAt=-1
    device.queue.onSubmittedWorkDone().then(()=>{readyAt=Math.round(performance.now())})
  }
  frames++
  if(now-last>500){
    fps=Math.round(frames*1000/(now-last))
    frames=0
    last=now
  }
  $('status').textContent=[
    (fps||'…')+' FPS  /  '+count.toLocaleString()+(count===1?' tree':' trees'),
    ...(test?[report||('Orbit '+step+'/360')]:[]),
    'Cards submitted   '+submitted.toLocaleString(),
    '256²   '+resident.size+'/144    1024²   '+owners.filter(i=>i>=0).length+'/8',
    'GLB instances   '+near.length,
    ...(mode===1?['Center tree   '+point.set(trees[0],height,trees[1]).distanceTo(eye).toFixed(1)+' m']:[]),
    'First GPU frame   '+(first||'…')+' ms',
    'Base cache   '+(readyAt>0?readyAt+' ms':'baking…')
  ].join('\n')
  if(measuring)scorePair()
  else if(!report)requestAnimationFrame(frame)
}
requestAnimationFrame(frame)
