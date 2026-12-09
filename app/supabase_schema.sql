-- Pega esto en Supabase > SQL Editor > Run (una sola vez).
create table if not exists contactos (
  id bigint generated always as identity primary key,
  contacto text not null,
  laguna text,
  creado timestamptz default now()
);

create table if not exists diario_visitas (
  id bigint generated always as identity primary key,
  laguna text not null,
  fecha_hora_lima text not null,
  t_obs double precision, v_obs double precision,
  t_mod double precision, v_mod double precision,
  t_gfs double precision, v_gfs double precision,
  creado timestamptz default now()
);

alter table contactos enable row level security;
alter table diario_visitas enable row level security;

-- La app (clave anon) puede AGREGAR contactos, pero no leerlos: así los contactos quedan privados.
create policy "anon agrega contactos" on contactos for insert to anon with check (true);
-- El diario sí se agrega y se lee, para comparar observado vs pronosticado.
create policy "anon agrega diario" on diario_visitas for insert to anon with check (true);
create policy "anon lee diario" on diario_visitas for select to anon using (true);

-- Permisos de la API para la clave anon (necesarios si "Grant API access to new tables" quedó sin marcar).
grant usage on schema public to anon;
grant insert on contactos to anon;
grant insert, select on diario_visitas to anon;

-- ===== Perfil y viajes con código de viajero (segunda parte; ejecuta SOLO esto si ya corriste lo anterior) =====
-- No se guarda ningún dato de salud: solo edad (rango), experiencia y actividad.
create table if not exists viajeros (
  id bigint generated always as identity primary key,
  codigo text not null,
  edad_rango text, experiencia text, actividad text,
  creado timestamptz default now()
);
create table if not exists viajes (
  id bigint generated always as identity primary key,
  codigo text not null,
  laguna text not null,
  fecha_viaje text not null,
  decision text, salir text, nota text,
  creado timestamptz default now()
);
alter table viajeros enable row level security;
alter table viajes enable row level security;
create policy "anon agrega viajeros" on viajeros for insert to anon with check (true);
create policy "anon lee viajeros" on viajeros for select to anon using (true);
create policy "anon agrega viajes" on viajes for insert to anon with check (true);
create policy "anon lee viajes" on viajes for select to anon using (true);
grant insert, select on viajeros to anon;
grant insert, select on viajes to anon;

-- ===== Tercera parte (registro personalizado): ejecuta SOLO esto si ya corriste lo anterior =====
-- Nombre con el que la app te saluda y la laguna que te interesa. Tampoco aquí se guarda ningún dato de salud.
alter table viajeros add column if not exists nombre text;
alter table viajeros add column if not exists laguna_interes text;
alter table viajeros add column if not exists acompanantes text;

-- ===== Cuarta parte (pasaporte de lagunas): ejecuta SOLO esto si ya corriste lo anterior =====
-- Recuerdos de cada visita: impresiones del paseo, nunca datos de salud. Las fotos NO se guardan.
create table if not exists recuerdos (
  id bigint generated always as identity primary key,
  codigo text not null,
  laguna text not null,
  fecha_viaje text not null,
  estrellas int, cielo text, nevados text, frio text, esfuerzo text, recuerdo text,
  t_obs double precision,
  creado timestamptz default now()
);
alter table recuerdos enable row level security;
create policy "anon agrega recuerdos" on recuerdos for insert to anon with check (true);
create policy "anon lee recuerdos" on recuerdos for select to anon using (true);
grant insert, select on recuerdos to anon;
