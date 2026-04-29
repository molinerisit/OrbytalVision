import assert from 'node:assert/strict';

const { hashPassword, verifyPassword } = await import('../dist/common/password.js');
const { createAccessToken, verifyAccessToken } = await import('../dist/common/token.js');
const { validateRequiredStringFields, readStringField } = await import('../dist/common/validation.js');

const run = (name, fn) => {
  try {
    fn();
    console.log(`✓ ${name}`);
  } catch (error) {
    console.error(`✗ ${name}`);
    throw error;
  }
};

run('password hashing validates correct password', () => {
  const hash = hashPassword('super-secret-123');
  assert.equal(verifyPassword('super-secret-123', hash), true);
  assert.equal(verifyPassword('wrong-pass', hash), false);
});

run('token verification accepts valid token', () => {
  const token = createAccessToken({ userId: 'u1', companyId: 'c1', role: 'admin' }, 'secret', 60);
  const payload = verifyAccessToken(token, 'secret');
  assert.ok(payload);
  assert.equal(payload?.companyId, 'c1');
  assert.equal(payload?.userId, 'u1');
});

run('token verification rejects invalid secret', () => {
  const token = createAccessToken({ userId: 'u1', companyId: 'c1', role: 'employee' }, 'secret-a', 60);
  const payload = verifyAccessToken(token, 'secret-b');
  assert.equal(payload, undefined);
});

run('validation utility reports required and min length', () => {
  const invalid = validateRequiredStringFields({ email: 'a@b' }, [
    { field: 'email', minLength: 5 },
    { field: 'password', minLength: 8 },
  ]);

  assert.equal(invalid.ok, false);
  if (!invalid.ok) {
    assert.equal(invalid.errors.password, 'required');
    assert.equal(invalid.errors.email, 'min_length_5');
  }

  const valid = validateRequiredStringFields({ email: 'admin@flux.io', password: 'password123' }, [
    { field: 'email', minLength: 5 },
    { field: 'password', minLength: 8 },
  ]);
  assert.equal(valid.ok, true);
});

run('readStringField trims values', () => {
  assert.equal(readStringField({ email: '  admin@flux.io  ' }, 'email'), 'admin@flux.io');
  assert.equal(readStringField({ email: 42 }, 'email'), '');
});

console.log('\nAll common tests passed.');
