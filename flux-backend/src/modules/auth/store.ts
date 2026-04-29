import { Role } from '../../common/types';

export interface Company {
  id: string;
  name: string;
  timezone: string;
}

export interface User {
  id: string;
  companyId: string;
  email: string;
  passwordHash: string;
  role: Role;
}

export interface RefreshSession {
  refreshToken: string;
  userId: string;
  companyId: string;
  role: Role;
  expiresAt: number;
}

export const companies: Record<string, Company> = {};
export const usersByEmail: Record<string, User> = {};
export const refreshSessions: Record<string, RefreshSession> = {};
