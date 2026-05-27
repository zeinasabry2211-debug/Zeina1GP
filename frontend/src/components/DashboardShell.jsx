import { Link } from 'react-router-dom';

/** SaaS-style shell: dark sidebar, cream main workspace (Finance inspo). */
export default function DashboardShell({
  brandTitle = 'Adaptive Grading',
  brandSubtitle,
  navItems,
  activeId,
  onNavSelect,
  user,
  onLogout,
  children,
  headerTitle = 'Dashboard',
  headerRight,
}) {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark" aria-hidden />
          <div>
            <div className="brand-title">{brandTitle}</div>
            {brandSubtitle && <div className="brand-sub muted">{brandSubtitle}</div>}
          </div>
        </div>
        <nav className="nav" aria-label="Main">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              className={activeId === item.id ? 'nav-item active' : 'nav-item'}
              onClick={() => onNavSelect(item.id)}
            >
              {item.icon && <span className="nav-ico" aria-hidden>{item.icon}</span>}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="sidebar-user small muted">{user?.fullName}</div>
          <button type="button" className="btn nav-logout" onClick={onLogout}>
            Log out
          </button>
        </div>
      </aside>
      <div className="main-column">
        <header className="topbar">
          <h1 className="page-title">{headerTitle}</h1>
          <div className="topbar-actions">
            {headerRight}
            <Link to="/login" className="topbar-link small muted">
              Switch account
            </Link>
          </div>
        </header>
        <div className="main-inner">{children}</div>
      </div>
    </div>
  );
}
