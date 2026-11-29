"""Small, offline browser smoke for the real-stars port; no server/downloads."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright
from project.server import create_app
from project.scene import Params

client=TestClient(create_app(Params(),default_res=16))
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    page=browser.new_page(viewport={'width':1280,'height':850})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    def handle(route):
        req=route.request
        response=client.request(req.method,req.url.replace('http://orbit.test',''),
                                content=req.post_data_buffer,headers=req.headers)
        route.fulfill(status=response.status_code,headers=dict(response.headers),body=response.content)
    page.route('http://orbit.test/**',handle)
    page.goto('http://orbit.test/')
    page.wait_for_function("document.querySelectorAll('.sequence-frame').length===2",timeout=60000)
    page.locator('#sequence-list button').nth(1).click()
    page.wait_for_function("document.querySelector('#evolution-status').textContent==='Image 2 formed'")
    assert 'Unique real hosts' in page.locator('#stats-grid').inner_text()
    page.locator('#demo-count').fill('3')
    page.locator('#btn-demo').click()
    page.wait_for_function("document.querySelectorAll('.sequence-frame').length===3")
    page.locator('#sequence-list button').nth(2).click()
    page.wait_for_function("document.querySelector('#evolution-status').textContent==='Image 3 formed'")
    # Verify the actual GPU data path against analytical primary eclipse values.
    result=page.evaluate('''async()=>{
      const {decodeResponse,evolvedState}=await import('/kinematics.js');
      const {ImageView}=await import('/imageview.js');
      const fd=new FormData();fd.append('res',4);fd.append('count',3);
      const data=decodeResponse(await(await fetch('/api/solve-demo',{method:'POST',body:fd})).json());
      const canvas=document.createElement('canvas');canvas.style.cssText='width:4px;height:4px;position:absolute;left:-100px';document.body.append(canvas);
      const v=new ImageView(canvas,{});v.setData(data);v.cam={cx:2,cy:2,halfH:2};
      let worst=0;
      const srgb=c=>c<=.0031308?c*12.92:1.055*Math.pow(c,1/2.4)-.055;
      for(const t of data.report.formation_times) {
        v.render(t);const pixels=new Uint8Array(4*4*4);v.gl.readPixels(0,0,4,4,v.gl.RGBA,v.gl.UNSIGNED_BYTE,pixels);
        for(let row=0;row<4;row++)for(let col=0;col<4;col++) {
          const i=row*4+col,s=evolvedState(data,t,i);
          for(let k=0;k<3;k++) {
            const expected=srgb((data.star[i*4+k]*.9+.1)*.855*s.alpha*Math.PI/4+data.params.bg_linear[k]*(1-Math.PI/4))*255;
            worst=Math.max(worst,Math.abs(pixels[((3-row)*4+col)*4+k]-expected));
          }
        }
      }
      return worst;
    }''')
    print('GPU primary-eclipse max byte error:',result)
    assert result<1.1
    page.locator('#gl-canvas').click(position={'x':400,'y':300})
    page.wait_for_function("!document.querySelector('#hud-3d').classList.contains('hidden')")
    assert 'Star:' in page.locator('#hud-3d-metrics').inner_text()
    assert 'P birth/current' in page.locator('#hud-3d-metrics').inner_text()
    page.locator('#btn-tilt-3d').click()
    page.wait_for_timeout(1000)
    page.keyboard.press('Escape')
    page.wait_for_function("document.querySelector('#mode-pill').textContent.startsWith('Image View')")
    page.screenshot(path='/private/tmp/orbit-real-stars-port.png')
    assert not errors,errors
    print('Three-image UI, GPU, NASA card, exact-perspective entry, Tilt 3D and exit passed.')
    browser.close()
