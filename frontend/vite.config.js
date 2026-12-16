import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig(({mode})=>{
  const env = loadEnv(mode, process.cwd(), '');
  const target = env.VITE_API_TARGET || 'http://127.0.0.1:8765';
  return {plugins:[react()],server:{host:'127.0.0.1',port:5173,strictPort:false,proxy:{'/api':target,'/docs':target,'/openapi.json':target,'/redoc':target}}};
});
