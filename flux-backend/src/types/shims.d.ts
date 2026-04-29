declare module 'express' {
  export interface Request {
    header(name: string): string | undefined;
    query: Record<string, unknown>;
    params: Record<string, string>;
    body?: unknown;
    auth?: any;
  }

  export interface Response {
    status(code: number): Response;
    json(body: unknown): Response;
    send(body?: unknown): Response;
  }

  export type NextFunction = () => void;
  export type Handler = (req: Request, res: Response, next?: NextFunction) => void;

  export interface Router {
    get(path: string, ...handlers: Handler[]): Router;
    post(path: string, ...handlers: Handler[]): Router;
    patch(path: string, ...handlers: Handler[]): Router;
    delete(path: string, ...handlers: Handler[]): Router;
    use(...args: unknown[]): Router;
  }

  export interface ExpressApp {
    use(...args: unknown[]): ExpressApp;
    get(path: string, ...handlers: Handler[]): ExpressApp;
    listen(port: number, cb?: () => void): void;
  }

  export function Router(): Router;

  interface ExpressModule {
    (): ExpressApp;
    json(): Handler;
  }

  const express: ExpressModule;
  export default express;
}

declare module 'crypto' {
  interface Hmac {
    update(data: string): Hmac;
    digest(encoding: 'base64url'): string;
  }

  export function createHmac(algorithm: string, key: string): Hmac;
  export function randomBytes(size: number): { toString(encoding: 'hex'): string };
  export function scryptSync(password: string, salt: string, keylen: number): { toString(encoding: 'hex'): string; length: number };
  export function timingSafeEqual(a: unknown, b: unknown): boolean;
}

declare const process: {
  env: Record<string, string | undefined>;
};

declare const Buffer: {
  from(value: string, encoding: 'utf8' | 'base64url' | 'hex'): { toString(encoding: 'utf8' | 'base64url' | 'hex'): string; length: number };
};
