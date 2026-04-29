import { createApp } from './app';

const isProduction = process.env.NODE_ENV === 'production';
const authSecret = process.env.FLUX_AUTH_SECRET;

if (isProduction && (!authSecret || authSecret === 'dev-secret-change-me')) {
  throw new Error('FLUX_AUTH_SECRET must be set to a strong value in production');
}

const port = Number(process.env.PORT ?? 4000);
const app = createApp();

app.listen(port, () => {
  // eslint-disable-next-line no-console
  console.log(`Flux backend running on http://localhost:${port}`);
});
