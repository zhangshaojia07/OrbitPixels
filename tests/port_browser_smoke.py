"""Read back real WebGL pixels after three PNG uploads; optionally use live HTTP."""
import io
import os
import sys
from pathlib import Path

from PIL import Image
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from project.server import create_app
from project.scene import Params


def png_inputs(size):
    inputs, targets = [], []
    for j in range(3):
        pixels = []
        for y in range(size):
            for x in range(size):
                rgb = [(255 if (x+y) % 2 else 0,)*3,
                       (17*x, 17*y, 255-17*x),
                       (255 if x==y else 31, 80 if x>y else 180, 17*y)][j]
                pixels.extend(rgb)
        img = Image.frombytes('RGB', (size, size), bytes(pixels))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        inputs.append(dict(name=f'pattern-{j}.png', mimeType='image/png', buffer=buf.getvalue()))
        targets.append(pixels)
    return inputs, targets


with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True, args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    page = browser.new_page(viewport={'width':1280,'height':850}, device_scale_factor=1)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    base = os.environ.get('ORBIT_BASE_URL', 'http://orbit.test').rstrip('/')
    if base == 'http://orbit.test':
        client = TestClient(create_app(Params(), default_res=16))

        def handle(route):
            req = route.request
            response = client.request(req.method, req.url.removeprefix(base),
                                      content=req.post_data_buffer, headers=req.headers)
            route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)
        page.route(base + '/**', handle)

    assert page.goto(base + '/').status == 200
    page.wait_for_function("document.querySelectorAll('.sequence-frame').length===2",timeout=60000)
    page.locator('#sequence-list button').nth(1).click()
    page.wait_for_function("document.querySelector('#evolution-status').textContent==='Image 2 formed'")
    assert 'Unique real hosts' in page.locator('#stats-grid').inner_text()

    resolution = page.locator('#res-slider')
    demo_size = 32 if resolution.input_value() == '48' else 48
    assert page.locator('#btn-solve').inner_text() == 'Generate demo'
    with page.expect_response(lambda res: res.url == base + '/api/solve-demo') as resized:
        resolution.fill(str(demo_size))
    assert resized.value.status == 200
    assert resized.value.json()['report']['shape'] == [demo_size, demo_size]
    page.wait_for_function("size => document.querySelector('.sequence-frame canvas').width === size", arg=demo_size)

    files, targets = png_inputs(16)
    page.locator('#files-input').set_input_files(files)
    with page.expect_response(lambda res: res.url == base + '/api/solve') as upload:
        resolution.fill('16')
    assert upload.value.status == 200
    data = upload.value.json()
    assert data['report']['shape'] == [16, 16]
    page.wait_for_function("document.querySelectorAll('.sequence-frame').length===3")
    page.locator('#sequence-list button').nth(2).click()
    page.wait_for_function("document.querySelector('#evolution-status').textContent==='Image 3 formed'")

    # One framebuffer pixel per system exercises the image-view optical transfer.
    # Expected brightness is calculated from the original PNG bytes, independently
    # of the solver, its target previews, and its optical states.
    results = page.evaluate("""async ([json, targets]) => {
      const {decodeResponse} = await import('/kinematics.js');
      const {ImageView} = await import('/imageview.js');
      const data = decodeResponse(json), [h,w] = data.shape;
      const canvas = document.createElement('canvas');
      canvas.style.cssText = 'width:'+w+'px;height:'+h+'px;position:absolute;left:-100px';
      document.body.append(canvas);
      const view = new ImageView(canvas, {});
      view.setData(data);
      view.cam = {cx:w/2, cy:h/2, halfH:h/2};
      const linear = v => v<=.04045 ? v/12.92 : ((v+.055)/1.055)**2.4;
      const srgb = c => c<=.0031308 ? c*12.92 : 1.055*c**(1/2.4)-.055;
      return data.report.formation_times.map((t,j) => {
        view.render(t);
        const pixels = new Uint8Array(w*h*4), gl = view.gl;
        gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
        let max=0,sum=0;
        for(let y=0;y<h;y++) for(let x=0;x<w;x++) {
          const i=y*w+x;
          const luminance = [.2126,.7152,.0722].reduce((v,a,k)=>v+a*linear(targets[j][3*i+k]/255),0);
          for(let k=0;k<3;k++) {
            const expected=srgb((data.star[i*4+k]*.9+.1)*.855*luminance*Math.PI/4
                                +data.params.bg_linear[k]*(1-Math.PI/4))*255;
            const error=Math.abs(pixels[((h-1-y)*w+x)*4+k]-expected);
            max=Math.max(max,error);
            sum+=error;
          }
        }
        return {max,mean:sum/(3*w*h)};
      });
    }""", [data, targets])
    print('GPU error in 8-bit channel levels per upload:', results)
    print('Transmission errors:', data['report']['errors'])
    print('Timing sources:', page.locator('#stats-grid').inner_text().split('Timing sources')[1].split('pixels')[0].strip(), 'pixels')
    print('Shared transition durations in years:', [e['duration_years'] for e in data['epochs'] if e['kind']=='migration'])
    assert max(r['max'] for r in results) < 1.1
    page.locator('#gl-canvas').click(position={'x':400,'y':300})
    page.wait_for_function("document.querySelector('#hud-live-alpha')?.textContent.includes('Selected endpoint')")
    card = page.locator('#hud-3d-metrics').inner_text()
    assert all(label in card for label in ('Star:', 'P birth/current', 'KOI', 'Allowed Δω'))
    page.locator('#btn-tilt-3d').click()
    page.wait_for_timeout(1000)
    page.keyboard.press('Escape')
    page.wait_for_function("document.querySelector('#mode-pill').textContent.startsWith('Image View')")
    for f in files:
        page.get_by_role('button', name='Remove image: ' + f['name']).click()
    with page.expect_response(lambda res: res.url == base + '/api/solve-demo') as fallback:
        page.get_by_role('button', name='Generate demo').click()
    assert fallback.value.json()['report']['image_count'] == 2
    page.wait_for_function("document.querySelectorAll('.sequence-frame').length===2")
    assert not errors,errors
    print('Demo resizing, upload resizing, WebGL readback, 3D inspector and fallback after last removal passed.')
    browser.close()
