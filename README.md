Your output shows **the exact cause** of the Docker “Bus error (core dumped)”:

# ❌ **Your C: drive is 99% full**

```
C:\   238G total  
      235G used  
      3.0G free  → **99% usage**
```

Docker Desktop **stores ALL images, layers, builds, and WSL2 virtual disks on C:**
When C: drops under ~5–10 GB free, **Docker crashes with Bus errors, WSL errors, and BuildKit failures**.

This is why your builds fail during the “exporting layers” step — it’s writing several GB, but the disk is full.

---

# ✅ **100% confirmed solution: Free space on C:**

You need at least **15–20 GB free** for large images.

---

# 👉 What to delete (safe options)

### **1. Delete old Docker images + containers**

Inside WSL:

```bash
docker system prune -a
docker volume prune
docker builder prune
```

This can free **10–30 GB** if you build large images.

---

### **2. Delete the Docker WSL disk**

Docker Desktop stores a huge "ext4.vhdx" in:

```
C:\Users\<your_user>\AppData\Local\Docker\wsl\data\ext4.vhdx
```

Often > 20–60 GB.

If you can afford to lose Docker data:

1. Quit Docker Desktop
2. Delete (or move) that file
3. Restart Docker Desktop (it recreates it empty)

This frees tens of GB.

---

### **3. Clean Windows temp**

Run:

```
cleanmgr
```

Or Settings → System → Storage → **Temporary Files**
Check:

* Windows Update Cache
* Temp Files
* Recycle Bin
* Delivery Optimization

---

### **4. Uninstall large unused apps on Windows**

Games, Adobe apps, VS builds, etc.

---

# Optional: Move Docker storage OFF C: drive

If you have another disk (D:, E:, etc.):

### Docker Desktop → Settings → **Resources → Advanced → Disk Image Location**

Move it to a different drive (very recommended for WSL2 users).

---

# After freeing space

Restart everything:

```bash
wsl --shutdown
```

Then:

```bash
docker compose -f docker-compose.dev.yml build
```

Your build should work normally.

---

# If you want, I can help you:

* locate large folders
* find big Docker files
* configure Docker to use another disk
* compress your WSL2 virtual disk

Just tell me.
