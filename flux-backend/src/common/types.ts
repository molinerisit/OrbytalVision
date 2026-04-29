export type Role = 'admin' | 'employee';

export interface AuthContext {
  userId: string;
  companyId: string;
  role: Role;
}
