# Putting the app online

One small server runs three containers: Postgres, the app, and a tunnel. The tunnel connects outwards
and gives the app a public HTTPS address, so the server needs no public IPv4 address and no open web
port. The address-masking model stays on Modal (`deploy/modal_llm.py`); while it is asleep or down, the
small models on the server mask instead.

Needs: Docker with Compose, 2 CPUs, 2 GB of free memory (the app uses about 1 GB) and 5 GB of disk.

## 1. Choose the public address

| | Cloudflare Tunnel | Tailscale Funnel |
|---|---|---|
| Address | your own domain | `https://ndr-desk.<your tailnet>.ts.net` |
| Needs | a domain on Cloudflare | a free Tailscale account |
| Profile | `cloudflare` | `tailscale` |

- **Cloudflare:** Zero Trust → Networks → Tunnels → create one, and copy its token. Add a public
  hostname with the service `http://localhost:8000`.
- **Tailscale:** turn on MagicDNS and HTTPS certificates under DNS, allow Funnel for the machine
  under Access controls (`"nodeAttrs": [{"target": ["autogroup:member"], "attr": ["funnel"]}]`), and
  create an auth key under Settings → Keys. Set the key's owner to yourself, without a tag, so that
  rule covers it.

## 2. Copy the app and its settings

On the server:

```bash
git clone https://github.com/Nisarg9189/NDR-Agent.git /opt/ndr-agent
```

From your own machine, in the repository, with the server's address in `SERVER` (an IPv6 address in
square brackets, such as `root@[2001:db8::1]`):

```bash
scp .env "$SERVER:/opt/ndr-agent/.env"
rsync -a --mkpath models/pii models/address models/newmean "$SERVER:/opt/ndr-agent/models/"
```

Neither the keys nor the models are in Git or in the image. Then, on the server, in
`/opt/ndr-agent/.env`:

- Set `POSTGRES_PASSWORD` to the output of `openssl rand -hex 24`.
- Set `TUNNEL_TOKEN` or `TS_AUTHKEY`.
- Keep `NDR_EVAL_HOOKS=1` for the competition's tests, and leave `NDR_FEED` empty.
- Run `chmod 600 .env`.

`DATABASE_URL` and the model folders are set by `deploy/compose.yml`, whatever the file says. Keep
`NDR_PHONE_SECRET` for as long as you keep the database: a new one forgets who said STOP.

## 3. Start it

Use the profile you chose:

```bash
cd /opt/ndr-agent
docker compose --env-file .env -f deploy/compose.yml --profile tailscale up -d --build --wait
```

## 4. Check it

- `https://<address>/health` answers `{"ok":true}`, from a phone on mobile data too.
- `https://<address>/app/ops/` lets you sign in, and **New chat** opens a chat.
- A wrong password five times on your phone locks out the phone and not your computer. If both are
  locked, the tunnel is hiding visitors' addresses.

## Later

- **Update:** `git pull`, then the command of step 3 again. Chats stay.
- **Logs:** `docker compose --env-file .env -f deploy/compose.yml logs app`.
- **Backup:** `docker exec ndr-online-db-1 pg_dump -U ndr ndr | gzip > ndr.sql.gz`.
- **Stop:** step 3's command with `down` in place of `up -d --build --wait`. Adding `-v` also deletes
  every chat and the list of customers who said STOP.

Run one copy only. The app holds the locks that stop a delivery being booked twice in its own memory.
