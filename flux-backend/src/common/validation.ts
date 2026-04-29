export interface StringFieldRule {
  field: string;
  minLength?: number;
}

export const readStringField = (body: unknown, field: string): string => {
  if (!body || typeof body !== 'object') {
    return '';
  }

  const raw = (body as Record<string, unknown>)[field];
  if (typeof raw !== 'string') {
    return '';
  }

  return raw.trim();
};

export const validateRequiredStringFields = (
  body: unknown,
  rules: StringFieldRule[],
): { ok: true } | { ok: false; errors: Record<string, string> } => {
  const errors: Record<string, string> = {};

  for (const rule of rules) {
    const value = readStringField(body, rule.field);
    if (!value) {
      errors[rule.field] = 'required';
      continue;
    }

    if (rule.minLength && value.length < rule.minLength) {
      errors[rule.field] = `min_length_${rule.minLength}`;
    }
  }

  return Object.keys(errors).length > 0 ? { ok: false, errors } : { ok: true };
};
