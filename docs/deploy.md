# Putting the app online

The app is online at <https://noilg.aiccloud.online>. One small server runs two containers, Postgres
and the app. The hosting company's web server holds the HTTPS certificate and passes visitors on to
port 80 of our server's private address. The address-masking model stays on Modal
(`deploy/modal_llm.py`); while it is asleep or down, the small models on the server mask instead.

Needs: Docker with Compose, 2 CPUs, 2 GB of free memory (the app uses about 1 GB) and 5 GB of disk.

## 1. Copy the app and its settings

On the server:

```bash
git clone https://github.com/Nisarg9189/NDR-Agent.git /opt/ndr-agent
```

From your own machine, in the repository, with the server's address in `SERVER` (an IPv6 address in
square brackets, such as `root@[2001:db8::1]`):

```bash
scp .env "$SERVER:/opt/ndr-agent/.env"
rsync -a models/pii models/address models/newmean "$SERVER:/opt/ndr-agent/models/"
```

Neither the keys nor the models are in Git or in the image. Then, on the server, in
`/opt/ndr-agent/.env`:

- Set `POSTGRES_PASSWORD` to the output of `openssl rand -hex 24`.
- Set `APP_BIND=10.10.10.90:80`, our server's private address.
- Set `PROXY_IP=37.187.159.43`, the web server in front.
- Keep `NDR_EVAL_HOOKS=1` for the competition's tests, and leave `NDR_FEED` empty.
- Run `chmod 600 .env`.

`DATABASE_URL` and the model folders are set by `deploy/compose.yml`, whatever the file says. Keep
`NDR_PHONE_SECRET` for as long as you keep the database: a new one forgets who said STOP.

## 2. Start it

```bash
cd /opt/ndr-agent
docker compose --env-file .env -f deploy/compose.yml up -d --build --wait
```

## 3. Check it

- `https://noilg.aiccloud.online/health` answers `{"ok":true}`, from a phone on mobile data too.
- `https://noilg.aiccloud.online/app/ops/` lets you sign in, and **New chat** opens a chat.
- A wrong password five times on your phone locks out the phone and not your computer. If both are
  locked, `PROXY_IP` is wrong: the app's log shows the address it sees.

## Later

- **Update:** `git pull`, then the command of step 2 again. Chats stay.
- **Logs:** `docker compose --env-file .env -f deploy/compose.yml logs app`.
- **Backup:** `docker exec ndr-online-db-1 pg_dump -U ndr ndr | gzip > ndr.sql.gz`.
- **Stop:** step 2's command with `down` in place of `up -d --build --wait`. Adding `-v` also deletes
  every chat and the list of customers who said STOP.

Run one copy only. The app holds the locks that stop a delivery being booked twice in its own memory.
