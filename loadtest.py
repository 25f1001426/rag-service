import asyncio, time, sys, httpx
async def main(url):
    async with httpx.AsyncClient(timeout=8, limits=httpx.Limits(max_connections=100), trust_env=False) as c:
        async def one(i):
            t=time.perf_counter()
            r=await c.post(url+"/query",json={"question":"Which port does PostgreSQL listen on?","top_k":3})
            assert r.status_code==200 and r.json()["sources"]==[20] and r.headers["access-control-allow-origin"]=="*"
            return time.perf_counter()-t
        t=time.perf_counter(); d=sorted(await asyncio.gather(*[one(i) for i in range(1000)]))
        print(f"1000 requests ok, total {time.perf_counter()-t:.2f}s, p50 {d[500]*1000:.0f}ms, p99 {d[990]*1000:.0f}ms, max {d[-1]*1000:.0f}ms")
        for kw in [dict(content=b"not json"),dict(json=[1]),dict(json={"question":5}),dict(json={"question":"x"*200000}),dict(json={"question":"Redis port?","top_k":"abc"}),dict(content=b'{"question":"Redis port","top_k":1e999}')]:
            r=await c.post(url+"/query",**kw); print(r.status_code,r.json()["sources"],r.headers["access-control-allow-origin"])
        r=await c.options(url+"/query",headers={"Origin":"https://x.test","Access-Control-Request-Method":"POST"}); print("OPTIONS",r.status_code,r.headers["access-control-allow-origin"])
        r=await c.post(url+"/query",json={"question":"What ports do PostgreSQL and MySQL listen on?","top_k":1}); print(r.json())
asyncio.run(main(sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:7860"))
