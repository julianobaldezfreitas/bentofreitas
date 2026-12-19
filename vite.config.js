import { defineConfig } from 'vite';
import fs from 'node:fs';
import path from 'node:path';

export default defineConfig({
  server: {
    port: 5173,
    host: true,
    watch: {
      ignored: ['**/*.zip', '**/dist/**', '**/fotos/**', '**/*.mp4'],
    },
  },
  plugins: [
    {
      name: 'copy-root-glb-on-build',
      closeBundle() {
        const glbName = 'Estadio_Bento_Freitas_Blender.glb';
        const src = path.resolve(__dirname, glbName);
        const dest = path.resolve(__dirname, 'dist', glbName);
        if (fs.existsSync(src) && fs.existsSync(path.dirname(dest))) {
          fs.copyFileSync(src, dest);
        }
      },
    },
  ],
});
